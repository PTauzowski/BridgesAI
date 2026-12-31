#!/usr/bin/env python
"""Write the ISENet sparse depth maps S for DTU (paper section 3.1.1, eq. 1-7).

    python make_priors.py --points-pattern '<Points>/stl/stl{scan:03d}_total.ply' --ratio 0.1 \
        --train-root <dtu_training> --test-root <dtu_test> --out <priors>

On DTU the paper builds S from the scanner reference cloud thinned to 10% (section 4.1.1); that is
the default here. Any other cloud (for example COLMAP sparse points, the "fair" variant) goes in
through --points-pattern. Training maps are written at 640 x 512 for the 49 views of every scan in
the train and val lists, test maps at 1600 x 1200 for the views in each test scan's cams/.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from isenet.data import TRAIN_H, TRAIN_W, read_scan_list  # noqa: E402
from isenet.io import read_cam_file  # noqa: E402
from isenet.priors import project_sparse_depth, save_sparse_depth, thin_points  # noqa: E402

HERE = Path(__file__).resolve().parent
TEST_H, TEST_W = 1200, 1600


def read_points(path):
    if str(path).endswith(".npy"):
        return np.load(path).astype(np.float64)
    from plyfile import PlyData

    vertex = PlyData.read(str(path))["vertex"]
    return np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)


def scan_number(scan):
    return int(scan.replace("scan", ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--points-pattern", required=True, help="path with {scan} (int), e.g. .../stl{scan:03d}_total.ply")
    parser.add_argument("--ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-root", type=Path)
    parser.add_argument("--train-lists", nargs="*", default=[str(HERE / "lists/dtu/train.txt"),
                                                             str(HERE / "lists/dtu/val.txt")])
    parser.add_argument("--test-root", type=Path)
    parser.add_argument("--test-list", default=str(HERE / "lists/dtu/test.txt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--thin-only", action="store_true",
                        help="only write the thinned clouds as <out>/thinned/scan{N}.npy (float32), so the full "
                             "reference clouds can be deleted; later runs read them with --ratio 1")
    args = parser.parse_args(argv)

    if args.thin_only:
        scans = {s for path in args.train_lists + [args.test_list] for s in read_scan_list(path)}
        (args.out / "thinned").mkdir(parents=True, exist_ok=True)
        for scan in sorted(scans, key=scan_number):
            points = thin_points(read_points(args.points_pattern.format(scan=scan_number(scan))), args.ratio,
                                 args.seed + scan_number(scan))
            np.save(args.out / "thinned" / f"{scan}.npy", points.astype(np.float32))
            print(f"{scan}: {len(points)} points kept", flush=True)
        (args.out / "thinned" / "thinned_record.json").write_text(json.dumps(
            {"points_pattern": args.points_pattern, "ratio": args.ratio, "seed": "seed + scan number"}, indent=2))
        return 0

    record = {"points_pattern": args.points_pattern, "ratio": args.ratio, "seed": args.seed, "scans": {}}
    jobs = []
    if args.train_root:
        scans = sorted({s for path in args.train_lists for s in read_scan_list(path)}, key=scan_number)
        jobs += [("train", s) for s in scans]
    if args.test_root:
        jobs += [("test", s) for s in read_scan_list(args.test_list)]

    for split, scan in jobs:
        out_dir = args.out / split / scan
        if out_dir.is_dir() and not args.overwrite and len(list(out_dir.glob("*.npz"))) >= 49:
            print(f"{split}/{scan}: exists, skipped")
            continue
        started = time.time()
        points = thin_points(read_points(args.points_pattern.format(scan=scan_number(scan))), args.ratio,
                             args.seed + scan_number(scan))
        out_dir.mkdir(parents=True, exist_ok=True)
        densities = []
        if split == "train":
            cams = [(vid, args.train_root / f"Cameras/train/{vid:08d}_cam.txt") for vid in range(49)]
            height, width, k_scale = TRAIN_H, TRAIN_W, 4.0
        else:
            cam_dir = args.test_root / scan / "cams"
            cams = [(int(p.name[:8]), p) for p in sorted(cam_dir.glob("*_cam.txt"))]
            height, width, k_scale = TEST_H, TEST_W, 1.0
        for vid, cam_path in cams:
            K, E, _, _ = read_cam_file(cam_path)
            K = K.copy()
            K[:2, :] *= k_scale
            depth = project_sparse_depth(points, K, E, height, width)
            save_sparse_depth(out_dir / f"{vid:08d}.npz", depth)
            densities.append(float(np.isfinite(depth).mean()))
        record["scans"][f"{split}/{scan}"] = {"points": int(len(points)), "views": len(cams),
                                              "mean_prior_density": float(np.mean(densities))}
        print(f"{split}/{scan}: {len(points)} points, {len(cams)} views, "
              f"prior density {np.mean(densities):.4f}, {time.time() - started:.1f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    record_path = args.out / "priors_record.json"
    if record_path.exists():
        old = json.loads(record_path.read_text())
        old["scans"].update(record["scans"])
        record["scans"] = old["scans"]
    record_path.write_text(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
