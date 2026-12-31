#!/usr/bin/env python
"""Make the first split, splits/stage1_primary.json (Section 3.2). CPU only.

30 interpolation views (interior frames of long acquisition groups), 30 extrapolation views (frames in the first or last
eighth of a group), and a buffer of 2 frames on each side of every held-out view, which is not used for training. The
rules are in icshm.data.splits. The file is written next to this repository's configs because it lists the digests of
the data set files.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from icshm.data.dataset import load_dataset  # noqa: E402
from icshm.data.splits import generate_split, validate_split, write_split  # noqa: E402
from icshm.utils.config import DatasetConfig, canonical_config_hash, load_config, resolve_config  # noqa: E402
from icshm.utils.reproducibility import capture_metadata, write_metadata_atomic  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the primary pose-blocked split")
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--output-path", type=Path, default=REPO_ROOT / "splits/stage1_primary.json")
    parser.add_argument("--split-seed", type=int, default=20260717)
    args = parser.parse_args()

    cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    config_hash = canonical_config_hash(cfg)
    dataset = load_dataset(cfg)

    split = generate_split(dataset, cfg, manifest_sha256=dataset.manifest.sha256, split_seed=args.split_seed)
    issues = validate_split(split, cfg)
    write_split(split, args.output_path)

    counts = {
        "train_labeled": len(split.train_labeled),
        "train_unlabeled": len(split.train_unlabeled),
        "val_interpolation": len(split.val_interpolation),
        "val_extrapolation": len(split.val_extrapolation),
        "excluded_buffer": len(split.excluded_buffer),
    }
    metadata = capture_metadata(
        {
            "protocol_id": "ICSHM2026-P2-S1-EPL-001",
            "stage": "split_generation",
            "dataset_config_sha256": config_hash,
            "dataset_manifest_sha256": dataset.manifest.sha256,
            "split_id": split.split_id,
            "split_sha256": split.sha256,
            "validation_issues": issues,
            "counts": counts,
        },
        repo_root=REPO_ROOT,
    )
    write_metadata_atomic(metadata, args.output_path.parent / "split_generation_metadata.json")

    print(f"Split written to {args.output_path} (sha256={split.sha256[:12]}...)")
    print(f"Counts: {counts}")
    if issues:
        print(f"VALIDATION ISSUES ({len(issues)}): {issues}")
        return 1
    print("Split validation: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
