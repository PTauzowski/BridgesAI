#!/usr/bin/env python
"""Turn the shared baseline export of the bridge into an MVSNet-format scene for test.py.

    python prepare_bridge.py --export <export> --out <bridge_root> --priors <prior_root>
    python test.py --ckpt <model> --test-root <bridge_root> --prior-root <prior_root> --scans bridge \
        --outdir <out> --interval-scale 1 --pixel-thresh 1 --min-views 5

ISENet is used as trained on DTU, without fine-tuning. Three things have to match DTU:

- Scale. S enters the FPN in raw units and the network saw depths around 680 mm, so the scene is
  scaled to put the median point depth at 680. The factor is in bridge_record.json; divide fused
  points by it to return to the export frame.
- Depth range. Per view, the 1st-99th percentile depth of the points it observed, widened by 20%
  (spec, gap table), written as depth_min and a 192-step interval. Hence --interval-scale 1.
- Source views. pair.txt ranks views by triangulated points shared with the reference, top 10.

S comes from SIFT features triangulated with the export's poses (make_colmap_priors.triangulate),
each view keeping the points it observed. Held-out images are not in the export, so they play no part.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from isenet.priors import project_sparse_depth, save_sparse_depth  # noqa: E402
from make_colmap_priors import triangulate  # noqa: E402

TARGET_DEPTH = 680.0  # middle of the DTU range
SCENE = "bridge"


def quaternion_to_rotation(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_export(export):
    """[(vid, image path, K, E)], height, width from the COLMAP text model of the export."""
    lines = [l for l in (export / "sparse/0/cameras.txt").read_text().splitlines() if l and not l.startswith("#")]
    _, model, width, height, fx, fy, cx, cy = lines[0].split()
    assert model == "PINHOLE" and len(lines) == 1, "the export has one shared PINHOLE camera"
    K = np.array([[float(fx), 0, float(cx)], [0, float(fy), float(cy)], [0, 0, 1]])
    views = []
    rows = [l for l in (export / "sparse/0/images.txt").read_text().splitlines() if not l.startswith("#")]
    for row in rows[0::2]:
        f = row.split()
        E = np.eye(4)
        E[:3, :3] = quaternion_to_rotation(*map(float, f[1:5]))
        E[:3, 3] = [float(v) for v in f[5:8]]
        views.append((int(f[0]), export / "images" / f[9], K, E))
    return views, int(height), int(width)


def view_depths(points, E):
    return (points @ E[:3, :3].T + E[:3, 3])[:, 2]


def write_cam(path, K, E, depth_min, depth_interval):
    with open(path, "w") as f:
        f.write("extrinsic\n")
        for row in E:
            f.write(" ".join(f"{v:.10f}" for v in row) + "\n")
        f.write("\nintrinsic\n")
        for row in K:
            f.write(" ".join(f"{v:.10f}" for v in row) + "\n")
        f.write(f"\n{depth_min:.6f} {depth_interval:.6f}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--priors", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="first N views only, for a quick check")
    parser.add_argument("--min-points", type=int, default=30, help="views with fewer observed points are left out")
    args = parser.parse_args(argv)

    from PIL import Image

    views, height, width = read_export(args.export)
    if args.limit:
        views = views[:args.limit]
    work = Path(tempfile.mkdtemp(prefix="colmap_bridge_"))
    try:
        points, ids = triangulate(views, height, width, work, with_ids=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    by_vid = {vid: (path, K, E) for vid, path, K, E in views}
    kept = [v for v in by_vid if len(points.get(v, ())) >= args.min_points]
    scale = TARGET_DEPTH / float(np.median(np.concatenate(
        [view_depths(points[v], by_vid[v][2]) for v in kept])))

    scene = args.out / SCENE
    (scene / "images").mkdir(parents=True, exist_ok=True)
    (scene / "cams").mkdir(exist_ok=True)
    prior_dir = args.priors / "test" / SCENE
    prior_dir.mkdir(parents=True, exist_ok=True)
    ranges = {}
    for vid in kept:
        path, K, E = by_vid[vid]
        E_scaled = E.copy()
        E_scaled[:3, 3] *= scale
        pts = points[vid] * scale
        z = view_depths(pts, E_scaled)
        lo, hi = np.percentile(z, [1, 99])
        margin = 0.2 * (hi - lo)
        depth_min = max(lo - margin, 1.0)
        interval = (hi + margin - depth_min) / 192
        ranges[vid] = (float(depth_min), float(depth_min + 192 * interval))
        write_cam(scene / "cams" / f"{vid:08d}_cam.txt", K, E_scaled, depth_min, interval)
        Image.open(path).convert("RGB").save(scene / "images" / f"{vid:08d}.jpg", quality=95)
        save_sparse_depth(prior_dir / f"{vid:08d}.npz", project_sparse_depth(pts, K, E_scaled, height, width))

    with open(scene / "pair.txt", "w") as f:
        f.write(f"{len(kept)}\n")
        for vid in kept:
            scores = sorted(((len(ids[vid] & ids[o]), o) for o in kept if o != vid), reverse=True)[:10]
            scores = [(s, o) for s, o in scores if s > 0]
            f.write(f"{vid}\n{len(scores)} " + " ".join(f"{o} {s}" for s, o in scores) + "\n")

    record = {"scale_to_network_units": scale, "views": len(kept), "views_dropped": len(views) - len(kept),
              "mean_points_per_view": float(np.mean([len(points[v]) for v in kept])),
              "median_depth_range": [float(np.median([r[i] for r in ranges.values()])) for i in (0, 1)],
              "export_record": json.loads((args.export / "export_record.json").read_text()).get("created_at_utc")}
    (args.out / "bridge_record.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
