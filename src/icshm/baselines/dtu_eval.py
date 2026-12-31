"""DTU surface-reconstruction metrics (Accuracy, Completeness, Chamfer "Overall").

This module ports the DTUeval-python algorithm (J. Zhang, MIT licence,
https://github.com/jzhangbs/DTUeval-python) to NumPy and SciPy. It is the version that 2DGS,
GOF, NeuS and most 3DGS surface papers use, and its authors report negligible differences from
the official MATLAB script. The steps are the same as theirs, in the same order:

1. Sample the mesh: its vertices plus a regular grid on every triangle, at ``density`` (0.2 mm).
2. Shuffle the points, then thin them greedily so that no two survivors are closer than
   ``density``.
3. Keep the points inside the bounding box ``BB`` (padded by ``patch``). Of those, the points that
   fall in an observed voxel of ``ObsMask`` form the accuracy set.
4. Accuracy ``mean_d2s``: the mean distance from the accuracy set to the reference ``stl`` points,
   over distances below ``max_dist`` (20 mm).
5. Completeness ``mean_s2d``: the mean distance from the reference points above the ground plane
   ``P`` to the in-box points of step 3, again over distances below ``max_dist``.
6. ``overall = (mean_d2s + mean_s2d) / 2``.

The only deliberate difference is the shuffle. Upstream draws an unseeded permutation, and here
``seed`` fixes it, so a run can be repeated exactly. It is recorded in the result.

``cull_mesh_with_masks`` ports the 2DGS mesh culling (``scripts/eval_dtu/evaluate_single_scene.py``),
which every 3DGS-family DTU number is computed after. A vertex survives if, in every view, it
projects outside the image or onto the object mask dilated by ``disk(24)``. The surviving mesh is
then mapped from the normalized frame back to DTU millimetres with ``scale_mat_0``.

The reference data is configurable because our layout keeps the masks under
``SampleSet/MVS Data/ObsMask`` and not under ``<dataset_dir>/ObsMask`` as upstream assumes.
"""

from __future__ import annotations

import dataclasses
import re
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

STANDARD_TEST_SCANS = (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)
DTU_IMAGE_SIZE = (1600, 1200)  # (W, H), hard-coded in the 2DGS culling as well.


class DtuEvalError(RuntimeError):
    """Raised for missing reference data or unreadable input geometry."""


# --------------------------------------------------------------------------------------------
# PLY I/O (vertices and triangle faces; enough for TSDF meshes, point clouds and DTU stl files)
# --------------------------------------------------------------------------------------------

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


@dataclasses.dataclass
class _PlyElement:
    name: str
    count: int
    properties: list  # (name, dtype) or (name, count_dtype, item_dtype) for lists


def _parse_ply_header(handle) -> tuple[str, list[_PlyElement]]:
    if handle.readline().strip() != b"ply":
        raise DtuEvalError("not a PLY file")
    fmt = None
    elements: list[_PlyElement] = []
    while True:
        line = handle.readline()
        if not line:
            raise DtuEvalError("PLY header has no end_header")
        tokens = line.decode("ascii", errors="replace").split()
        if not tokens or tokens[0] in ("comment", "obj_info"):
            continue
        if tokens[0] == "format":
            fmt = tokens[1]
        elif tokens[0] == "element":
            elements.append(_PlyElement(tokens[1], int(tokens[2]), []))
        elif tokens[0] == "property":
            if tokens[1] == "list":
                elements[-1].properties.append((tokens[4], _PLY_TYPES[tokens[2]], _PLY_TYPES[tokens[3]]))
            else:
                elements[-1].properties.append((tokens[2], _PLY_TYPES[tokens[1]]))
        elif tokens[0] == "end_header":
            break
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise DtuEvalError(f"unsupported PLY format {fmt!r}")
    return fmt, elements


def read_ply(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(vertices (N,3) float64, faces (M,3) int64 or None)``.

    Polygons with more than three corners are fan-triangulated.
    """
    path = Path(path)
    with path.open("rb") as handle:
        fmt, elements = _parse_ply_header(handle)
        endian = "<" if fmt == "binary_little_endian" else ">"
        vertices = None
        faces = None
        if fmt == "ascii":
            rest = handle.read().decode("ascii").split()
            pos = 0
        for element in elements:
            has_list = any(len(p) == 3 for p in element.properties)
            if fmt == "ascii":
                rows = []
                for _ in range(element.count):
                    row = []
                    for prop in element.properties:
                        if len(prop) == 3:
                            n = int(rest[pos])
                            row.append([float(x) for x in rest[pos + 1:pos + 1 + n]])
                            pos += 1 + n
                        else:
                            row.append(float(rest[pos]))
                            pos += 1
                    rows.append(row)
                names = [p[0] for p in element.properties]
                if element.name == "vertex":
                    cols = [names.index(c) for c in ("x", "y", "z")]
                    vertices = np.array([[r[c] for c in cols] for r in rows], dtype=np.float64).reshape(-1, 3)
                elif element.name == "face":
                    li = next(i for i, p in enumerate(element.properties) if len(p) == 3)
                    faces = _triangulate([np.asarray(r[li], dtype=np.int64) for r in rows])
                continue
            if not has_list:
                dtype = np.dtype([(p[0], endian + p[1]) for p in element.properties])
                data = np.frombuffer(handle.read(dtype.itemsize * element.count), dtype=dtype)
                if element.name == "vertex":
                    vertices = np.stack([data[c].astype(np.float64) for c in ("x", "y", "z")], axis=1)
                continue
            # Elements with list properties (faces): fast path for the common "one uchar/int list of
            # three indices and nothing else", general reader otherwise.
            props = element.properties
            if len(props) == 1 and element.count > 0:
                _, count_t, item_t = props[0]
                rec = np.dtype([("n", endian + count_t), ("i", endian + item_t, (3,))])
                start = handle.tell()
                probe = handle.read(rec.itemsize * element.count)
                data = np.frombuffer(probe, dtype=rec) if len(probe) == rec.itemsize * element.count else None
                if data is not None and np.all(data["n"] == 3):
                    if element.name == "face":
                        faces = data["i"].astype(np.int64)
                    continue
                handle.seek(start)
            polys = []
            for _ in range(element.count):
                poly = None
                for prop in props:
                    if len(prop) == 3:
                        cdt = np.dtype(endian + prop[1])
                        n = int(np.frombuffer(handle.read(cdt.itemsize), dtype=cdt)[0])
                        idt = np.dtype(endian + prop[2])
                        values = np.frombuffer(handle.read(idt.itemsize * n), dtype=idt)
                        if poly is None:
                            poly = values.astype(np.int64)
                    else:
                        handle.read(np.dtype(prop[1]).itemsize)
                polys.append(poly)
            if element.name == "face":
                faces = _triangulate(polys)
    if vertices is None:
        raise DtuEvalError(f"{path} has no vertex element")
    return vertices, faces


def _triangulate(polys: list[np.ndarray]) -> np.ndarray:
    tris = []
    for poly in polys:
        for k in range(1, len(poly) - 1):
            tris.append((poly[0], poly[k], poly[k + 1]))
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def write_ply_mesh(path: str | Path, vertices: np.ndarray, faces: np.ndarray | None = None) -> None:
    """Write a binary little-endian PLY with float64 vertices and optional uint32 triangle faces."""
    vertices = np.ascontiguousarray(vertices, dtype="<f8")
    faces = None if faces is None else np.asarray(faces, dtype=np.int64)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(vertices)}",
              "property double x", "property double y", "property double z"]
    if faces is not None:
        header += [f"element face {len(faces)}", "property list uchar uint vertex_indices"]
    header.append("end_header")
    with Path(path).open("wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        handle.write(vertices.tobytes())
        if faces is not None:
            rec = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<u4", (3,))])
            rec["n"] = 3
            rec["i"] = faces
            handle.write(rec.tobytes())


# --------------------------------------------------------------------------------------------
# The evaluation steps
# --------------------------------------------------------------------------------------------

def sample_mesh(vertices: np.ndarray, faces: np.ndarray, density: float) -> np.ndarray:
    """Vertices followed by the DTUeval-python triangle samples, in the upstream order.

    Upstream calls ``sample_single_tri`` once per triangle. This groups the triangles by their
    grid size ``(n1, n2)`` so each group is one vectorized step, then writes every triangle's
    samples back at its upstream position.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    tri_vert = vertices[np.asarray(faces, dtype=np.int64)]
    v1 = tri_vert[:, 1] - tri_vert[:, 0]
    v2 = tri_vert[:, 2] - tri_vert[:, 0]
    l1 = np.linalg.norm(v1, axis=-1)
    l2 = np.linalg.norm(v2, axis=-1)
    area2 = np.linalg.norm(np.cross(v1, v2), axis=-1)
    keep = area2 > 0
    v1, v2, l1, l2, area2, base = v1[keep], v2[keep], l1[keep], l2[keep], area2[keep], tri_vert[keep, 0]
    thr = density * np.sqrt(l1 * l2 / area2)
    n1 = np.floor(l1 / thr)
    n2 = np.floor(l2 / thr)

    pairs, inverse = np.unique(np.stack([n1, n2], axis=1), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    per_pair = []
    for a, b in pairs:
        c = np.mgrid[:a + 1, :b + 1].astype(np.float64) + 0.5
        c[0] /= max(a, 1e-7)
        c[1] /= max(b, 1e-7)
        c = np.transpose(c, (1, 2, 0))
        per_pair.append(c[c.sum(axis=-1) < 1])  # (m, 2)
    counts = np.array([len(k) for k in per_pair], dtype=np.int64)[inverse]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    samples = np.empty((int(offsets[-1]), 3), dtype=np.float64)
    for g, k in enumerate(per_pair):
        if len(k) == 0:
            continue
        tris = np.nonzero(inverse == g)[0]
        q = v1[tris, None, :] * k[None, :, :1] + v2[tris, None, :] * k[None, :, 1:] + base[tris, None, :]
        index = offsets[tris, None] + np.arange(len(k))[None, :]
        samples[index.reshape(-1)] = q.reshape(-1, 3)
    return np.concatenate([vertices, samples], axis=0)


def radius_downsample(points: np.ndarray, radius: float, chunk: int = 200_000) -> np.ndarray:
    """Greedy thinning in the given order: return the boolean mask of the kept points.

    Same rule as upstream: walk the points in order, and each point still kept removes every
    other point within ``radius`` (inclusive).
    """
    tree = cKDTree(points)
    mask = np.ones(len(points), dtype=bool)
    for start in range(0, len(points), chunk):
        neighbours = tree.query_ball_point(points[start:start + chunk], r=radius, workers=-1)
        for offset, idxs in enumerate(neighbours):
            curr = start + offset
            if mask[curr]:
                mask[idxs] = False
                mask[curr] = True
    return mask


def _mean_below(distances: np.ndarray, max_dist: float) -> float:
    selected = distances[distances < max_dist]
    return float(selected.mean()) if len(selected) else float("nan")


@dataclasses.dataclass(frozen=True)
class DtuReference:
    """Paths to one scan's reference data."""

    scan: int
    obs_mask_path: Path
    plane_path: Path
    stl_path: Path

    @classmethod
    def locate(cls, scan: int, obs_mask_dir: str | Path, stl_dir: str | Path) -> "DtuReference":
        obs_mask_dir, stl_dir = Path(obs_mask_dir), Path(stl_dir)
        ref = cls(
            scan=int(scan),
            obs_mask_path=obs_mask_dir / f"ObsMask{int(scan)}_10.mat",
            plane_path=obs_mask_dir / f"Plane{int(scan)}.mat",
            stl_path=stl_dir / f"stl{int(scan):03d}_total.ply",
        )
        missing = [str(p) for p in (ref.obs_mask_path, ref.plane_path, ref.stl_path) if not p.is_file()]
        if missing:
            raise DtuEvalError("missing DTU reference files: " + ", ".join(missing))
        return ref


def evaluate_points(
    data_pcd: np.ndarray,
    reference: DtuReference,
    *,
    density: float = 0.2,
    patch: float = 60.0,
    max_dist: float = 20.0,
    seed: int | None = 0,
    stl_points: np.ndarray | None = None,
    distances_out: str | Path | None = None,
) -> dict:
    """Score a point set in DTU millimetres. ``data_pcd`` is shuffled in a copy, never in place.

    ``distances_out`` saves the per-point distances behind both means (float32 ``.npz``:
    ``data_points``/``data_to_stl`` for accuracy, ``stl_points``/``stl_to_data`` for
    completeness). The figures use them; the metric does not.
    """
    data_pcd = np.array(data_pcd, dtype=np.float64, copy=True)
    np.random.default_rng(seed).shuffle(data_pcd, axis=0)
    data_down = data_pcd[radius_downsample(data_pcd, density)]

    obs = loadmat(str(reference.obs_mask_path))
    obs_mask, bb, res = obs["ObsMask"], obs["BB"].astype(np.float32), obs["Res"]
    inbound = ((data_down >= bb[:1] - patch) & (data_down < bb[1:] + patch * 2)).sum(axis=-1) == 3
    data_in = data_down[inbound]
    data_grid = np.around((data_in - bb[:1]) / res).astype(np.int32)
    grid_inbound = ((data_grid >= 0) & (data_grid < np.expand_dims(obs_mask.shape, 0))).sum(axis=-1) == 3
    data_grid_in = data_grid[grid_inbound]
    in_obs = obs_mask[data_grid_in[:, 0], data_grid_in[:, 1], data_grid_in[:, 2]].astype(bool)
    data_in_obs = data_in[grid_inbound][in_obs]

    stl = read_ply(reference.stl_path)[0] if stl_points is None else np.asarray(stl_points, dtype=np.float64)
    if len(data_in_obs) == 0 or len(data_in) == 0:
        raise DtuEvalError("no reconstructed points fall inside the DTU observation mask")
    dist_d2s, _ = cKDTree(stl).query(data_in_obs, k=1, workers=-1)
    mean_d2s = _mean_below(dist_d2s, max_dist)

    plane = loadmat(str(reference.plane_path))["P"].reshape(1, 4)
    stl_hom = np.concatenate([stl, np.ones_like(stl[:, :1])], axis=-1)
    stl_above = stl[(plane * stl_hom).sum(-1) > 0]
    dist_s2d, _ = cKDTree(data_in).query(stl_above, k=1, workers=-1)
    mean_s2d = _mean_below(dist_s2d, max_dist)

    if distances_out is not None:
        np.savez(distances_out, data_points=data_in_obs.astype(np.float32), data_to_stl=dist_d2s.astype(np.float32),
                 stl_points=stl_above.astype(np.float32), stl_to_data=dist_s2d.astype(np.float32),
                 max_dist=np.float32(max_dist))

    return {
        "scan": reference.scan,
        "mean_d2s": mean_d2s,
        "mean_s2d": mean_s2d,
        "overall": (mean_d2s + mean_s2d) / 2.0,
        "num_points_input": int(len(data_pcd)),
        "num_points_downsampled": int(len(data_down)),
        "num_points_in_obs_mask": int(len(data_in_obs)),
        "num_stl_points_above_plane": int(len(stl_above)),
        "params": {"density": density, "patch": patch, "max_dist": max_dist, "seed": seed},
        "algorithm": "DTUeval-python (jzhangbs, MIT) port, icshm.baselines.dtu_eval",
    }


def evaluate_mesh(vertices: np.ndarray, faces: np.ndarray, reference: DtuReference, **kwargs) -> dict:
    """Sample the mesh as upstream does, then score it with :func:`evaluate_points`."""
    density = kwargs.get("density", 0.2)
    result = evaluate_points(sample_mesh(vertices, faces, density), reference, **kwargs)
    result["mode"] = "mesh"
    return result


# --------------------------------------------------------------------------------------------
# 2DGS-style mesh culling in the normalized (cameras.npz) frame
# --------------------------------------------------------------------------------------------

def load_dtu_cameras(cameras_npz: str | Path, n_images: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Return the per-view 3x4 projections ``(world_mat @ scale_mat)[:3]`` and ``scale_mat_0``.

    2DGS decomposes each projection into K and a pose and multiplies them back together. That
    product equals the projection up to a scale factor, which the perspective division cancels,
    so the projection is used directly here.
    """
    cams = np.load(str(cameras_npz))
    projections = []
    for i in range(n_images):
        scale = cams[f"scale_mat_{i}"].astype(np.float32)
        world = cams[f"world_mat_{i}"].astype(np.float32)
        projections.append((world @ scale)[:3, :4].astype(np.float64))
    return projections, cams["scale_mat_0"].astype(np.float32)


def _disk(radius: int) -> np.ndarray:
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y) <= radius * radius


def cull_mesh_with_masks(
    vertices: np.ndarray,
    faces: np.ndarray,
    projections: list[np.ndarray],
    masks: list[np.ndarray],
    scale_mat: np.ndarray,
    image_size: tuple[int, int] = DTU_IMAGE_SIZE,
    dilation_radius: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Cull a normalized-frame mesh as 2DGS does and return it in DTU millimetres.

    ``masks`` are HxW arrays (any dtype, nonzero means object). The function returns
    ``(vertices_mm, faces)`` with unused vertices removed and faces re-indexed.
    """
    if len(projections) != len(masks):
        raise DtuEvalError(f"{len(projections)} cameras but {len(masks)} masks")
    width, height = image_size
    vertices = np.asarray(vertices, dtype=np.float64)
    hom = np.concatenate([vertices, np.ones_like(vertices[:, :1])], axis=1).astype(np.float32)
    footprint = _disk(dilation_radius)
    keep = np.ones(len(vertices), dtype=bool)
    for proj, mask in zip(projections, masks):
        cam = hom @ proj.astype(np.float32).T  # (N, 3)
        uv = cam[:, :2] / (cam[:, 2:3] + 1e-6)
        valid = (uv[:, 0] > 0) & (uv[:, 0] < width - 1) & (uv[:, 1] > 0) & (uv[:, 1] < height - 1)
        dilated = binary_dilation(np.asarray(mask) != 0, structure=footprint)
        hit = np.zeros(len(vertices), dtype=bool)
        cols = np.rint(uv[valid, 0]).astype(np.int64)
        rows = np.rint(uv[valid, 1]).astype(np.int64)
        hit[valid] = dilated[rows, cols]
        keep &= hit | ~valid
    face_keep = keep[faces].all(axis=1)
    # trimesh.update_vertices(mask) drops faces that reference removed vertices and re-indexes.
    remap = -np.ones(len(vertices), dtype=np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    new_faces = remap[faces[face_keep]]
    scale_mat = np.asarray(scale_mat, dtype=np.float64)
    out = vertices[keep] * scale_mat[0, 0] + scale_mat[:3, 3][None]
    return out, new_faces


def load_masks(mask_dir: str | Path) -> list[np.ndarray]:
    """Read ``mask/*.png`` sorted by name, channel 0 as upstream does."""
    from PIL import Image

    # Skip macOS AppleDouble files ("._000.png"), which a copy from a Mac can leave behind.
    paths = sorted(p for p in Path(mask_dir).glob("*.png") if not p.name.startswith("._"))
    if not paths:
        raise DtuEvalError(f"no masks in {mask_dir}")
    masks = []
    for p in paths:
        arr = np.asarray(Image.open(p))
        masks.append(arr[..., 0] if arr.ndim == 3 else arr)
    return masks


def scan_id_from_name(name: str) -> int:
    match = re.fullmatch(r"(?:scan)?(\d+)", name)
    if not match:
        raise DtuEvalError(f"cannot read a scan id from {name!r}")
    return int(match.group(1))


if __name__ == "__main__":  # pragma: no cover
    sys.exit("use scripts/dtu_evaluate.py")
