#!/usr/bin/env python
"""The near-plane rule (Section 3.6, Eq. 2) from the training cameras and the sparse points. CPU only.

    python scripts/near_plane_rule.py --points $EXPORT/points3D.ply --output <near_plane_rule.json>

Uses only the initial sparse points (86,322 on the first split) and the camera poses, nothing of a held-out image. Per
camera:
  nearest_any   distance from the camera centre to the nearest point;
  nearest_view  smallest view depth of the points that project inside the image;
  view_depth_q001 / q01 / q05 / median   quantiles of these view depths.
The rule is the 5th percentile over the TRAINING cameras of view_depth_q01 (0.184914 on the first split). The same
statistics of the held-out cameras are written for comparison only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from icshm.data.dataset import load_dataset  # noqa: E402
from icshm.data.splits import load_split  # noqa: E402
from icshm.geometry.cameras import apply_scene_transform, normalize_scene  # noqa: E402
from icshm.utils.config import DatasetConfig, load_config, resolve_config  # noqa: E402

PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "int8": "i1", "short": "i2", "ushort": "u2", "int": "i4", "int32": "i4",
             "uint": "u4", "uint32": "u4"}


def read_ply_xyz(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        header, props, n, fmt = [], [], None, None
        while True:
            line = f.readline().decode("ascii").strip()
            header.append(line)
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element vertex"):
                n = int(line.split()[2])
            elif line.startswith("property") and n is not None and len(props) >= 0 and "list" not in line:
                _, t, name = line.split()
                props.append((name, PLY_TYPES[t]))
            elif line == "end_header":
                break
        if fmt == "ascii":
            data = np.loadtxt(f, max_rows=n)
            cols = [p[0] for p in props]
            return data[:, [cols.index("x"), cols.index("y"), cols.index("z")]].astype(np.float64)
        endian = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([(name, endian + t) for name, t in props])
        data = np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype, count=n)
        return np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)


def stats(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(v.size), "min": float(v.min()), "p01": float(np.percentile(v, 1)),
            "p05": float(np.percentile(v, 5)), "median": float(np.median(v))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, default=REPO / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--split-path", type=Path, default=REPO / "splits/stage1_primary.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pts = read_ply_xyz(args.points)
    cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    dataset = load_dataset(cfg)
    split = load_split(args.split_path, expected_manifest_sha256=dataset.manifest.sha256)
    transform = normalize_scene(dataset.cameras.cameras)
    cams = {fid: apply_scene_transform(c, transform) for fid, c in dataset.cameras.cameras.items()}
    sets = {"train": list(split.train_labeled) + list(split.train_unlabeled),
            "val_interpolation": list(split.val_interpolation), "val_extrapolation": list(split.val_extrapolation)}
    per_camera = {}
    for ids in sets.values():
        for fid in ids:
            c = cams[fid]
            w2c = c.world_to_camera.double().numpy()
            pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
            centre = -w2c[:3, :3].T @ w2c[:3, 3]
            K = c.K.double().numpy()
            z = pc[:, 2]
            front = z > 1e-9
            u = K[0, 0] * pc[front, 0] / z[front] + K[0, 2]
            v = K[1, 1] * pc[front, 1] / z[front] + K[1, 2]
            inside = (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height)
            zin = z[front][inside]
            per_camera[fid] = {"nearest_any": float(np.linalg.norm(pts - centre, axis=1).min()),
                               "nearest_view": float(zin.min()) if inside.any() else None,
                               "view_depth_q001": float(np.quantile(zin, 0.001)) if inside.any() else None,
                               "view_depth_q01": float(np.quantile(zin, 0.01)) if inside.any() else None,
                               "view_depth_q05": float(np.quantile(zin, 0.05)) if inside.any() else None,
                               "view_depth_median": float(np.median(zin)) if inside.any() else None,
                               "points_in_view": int(inside.sum())}
    result = {"points": str(args.points), "num_points": int(len(pts)),
              "units": "normalised scene (p90 camera radius about the median centre = 1)",
              "summary": {name: {key: stats([per_camera[i][key] for i in ids if per_camera[i][key] is not None])
                                 for key in ("nearest_any", "nearest_view", "view_depth_q001",
                                                         "view_depth_q01", "view_depth_q05", "view_depth_median",
                                                         "points_in_view")} for name, ids in sets.items()},
              "per_camera": {str(k): v for k, v in per_camera.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
