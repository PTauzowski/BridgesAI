#!/usr/bin/env python
"""Unpack the CasMVSNet ``Depths_raw.zip`` for the training scans only, depth maps as compressed .npz.

    python pack_depths.py --zip <Depths_raw.zip> --out <dtu_training>/Depths_raw [--min-free-gb 50]

The zip holds 1600 x 1200 float32 PFMs (62 GB unpacked). Training reads only views 0-48 of the
scans in lists/dtu/train.txt, and most pixels are 0 (no ground truth), so each map goes in as a
lossless float32 .npz next to its depth_visual PNG; isenet.io.read_depth reads either form. The run
stops when the disk would drop below --min-free-gb: the server is shared.
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from isenet.data import read_scan_list  # noqa: E402
from isenet.io import parse_pfm  # noqa: E402

HERE = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scan-list", default=str(HERE / "lists/dtu/train.txt"))
    parser.add_argument("--views", type=int, default=49)
    parser.add_argument("--min-free-gb", type=float, default=50.0)
    args = parser.parse_args(argv)

    with zipfile.ZipFile(args.zip) as archive:
        names = set(archive.namelist())
        root = "Depths_raw" if any(n.startswith("Depths_raw/") for n in names) else "Depths"
        for scan in read_scan_list(args.scan_list):
            out_dir = args.out / scan
            out_dir.mkdir(parents=True, exist_ok=True)
            for vid in range(args.views):
                target = out_dir / f"depth_map_{vid:04d}.npz"
                if not target.exists():
                    depth = parse_pfm(archive.read(f"{root}/{scan}/depth_map_{vid:04d}.pfm"))
                    np.savez_compressed(target, depth=depth)
                visual = out_dir / f"depth_visual_{vid:04d}.png"
                if not visual.exists():
                    visual.write_bytes(archive.read(f"{root}/{scan}/depth_visual_{vid:04d}.png"))
            free_gb = shutil.disk_usage(args.out).free / 2 ** 30
            print(f"{scan}: done, {free_gb:.0f} GB free", flush=True)
            if free_gb < args.min_free_gb:
                print(f"stopping: free space below {args.min_free_gb} GB", flush=True)
                return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
