#!/usr/bin/env python
"""Write the shared input of all baselines (Section 3.10). CPU only.

    python scripts/export_for_baselines.py --output-dir $EXPORT

Same training images, undistorted cameras, scene normalisation and initial points as our models. Held-out photographs
and annotations are never written. See icshm.baselines.export and baselines/README.md.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from icshm.baselines.export import TRAIN_SETS, export_baseline_inputs  # noqa: E402
from icshm.data.dataset import load_dataset  # noqa: E402
from icshm.data.init_colors import colorize_sparse_cloud  # noqa: E402
from icshm.data.splits import load_split  # noqa: E402
from icshm.geometry.triangulation import read_tracks, triangulate_tracks  # noqa: E402
from icshm.utils.config import DatasetConfig, load_config, resolve_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--split-path", type=Path, default=REPO_ROOT / "splits/stage1_primary.json")
    args = parser.parse_args()

    cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    dataset = load_dataset(cfg)
    split = load_split(args.split_path, expected_manifest_sha256=dataset.manifest.sha256)

    tracks = read_tracks(Path(cfg.root) / cfg.colmap_dir / "images.txt")
    cloud = triangulate_tracks(tracks, dataset.cameras, cfg.initialization)
    train_ids = [int(f) for s in TRAIN_SETS for f in getattr(split, s)]
    colors = colorize_sparse_cloud(cloud, tracks, dataset.image_paths, train_frame_ids=train_ids)
    cloud_record = {"source": "triangulate_tracks over released COLMAP tracks (configs initialization gate)",
                    "rejection_counts": cloud.rejection_counts}

    summary = export_baseline_inputs(dataset, split, args.output_dir, cloud.points, colors, cloud_record)
    print(f"exported {len(summary.train_frame_ids)} training frames ({len(summary.labeled_frame_ids)} labeled), "
          f"{summary.num_points} points, eval cameras "
          + ", ".join(f"{k}={len(v)}" for k, v in summary.eval_frame_ids.items())
          + f" -> {summary.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
