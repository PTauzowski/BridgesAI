#!/usr/bin/env python
r"""Pack the renders of a baseline for the common evaluation script.

    python scripts/make_package.py --method nerfacto --rgb-dir <renders> --rgb-pattern '{frame_id}.png' \
        [--semantic-dir <label maps>] --output-dir <dir>/package
    python scripts/evaluate_package.py --package-dir <dir>/package --output <dir>/evaluation.json

The renders must be in the undistorted camera space of the baseline export (icshm.baselines.export). Without
--semantic-dir the method has no labels and its label scores have no meaning. The views are all held-out views of the
split unless --frame-ids is given.
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from icshm.baselines.package import load_render_dir, write_package  # noqa: E402
from icshm.geometry.cameras import read_colmap_text  # noqa: E402
from icshm.utils.config import DatasetConfig, load_config, resolve_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True)
    parser.add_argument("--rgb-dir", type=Path, required=True)
    parser.add_argument("--rgb-pattern", default="{frame_id}.png")
    parser.add_argument("--semantic-dir", type=Path, default=None)
    parser.add_argument("--semantic-pattern", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-ids", type=int, nargs="*", default=None)
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--split-path", type=Path, default=REPO_ROOT / "splits/stage1_primary.json")
    parser.add_argument("--no-rgb-metrics", action="store_true",
                        help="semantics-only method (2D segmentation): its RGB metrics are meaningless")
    parser.add_argument("--provenance", type=Path, default=None, help="JSON file copied into metadata.provenance")
    args = parser.parse_args()

    cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    cameras = read_colmap_text(Path(cfg.root) / cfg.colmap_dir).cameras
    frame_ids = args.frame_ids
    if frame_ids is None:
        data = json.loads(args.split_path.read_text())
        frame_ids = sorted(int(f) for s in ("val_interpolation", "val_extrapolation") for f in data["sets"][s])
    views = load_render_dir(args.rgb_dir, frame_ids, args.rgb_pattern, args.semantic_dir, args.semantic_pattern)
    provenance = json.loads(args.provenance.read_text()) if args.provenance else {}
    write_package(args.output_dir, views, cameras, args.method, provenance,
                  rgb_available=not args.no_rgb_metrics)
    print(f"packed {len(views)} views of {args.method} -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
