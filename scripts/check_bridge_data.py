#!/usr/bin/env python
"""Check the bridge data set: load all images, annotations and cameras, and write validation.json, validation.md and
overlays of the annotations. CPU only.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from icshm.geometry.validation import validate_scene, write_validation_report  # noqa: E402
from icshm.utils.config import DatasetConfig, canonical_config_hash, load_config, resolve_config  # noqa: E402
from icshm.utils.reproducibility import capture_metadata, write_metadata_atomic  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate A dataset/geometry validation")
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data_cache/validation")
    args = parser.parse_args()

    cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    config_hash = canonical_config_hash(cfg)

    report = validate_scene(cfg, args.output_dir)
    write_validation_report(report, args.output_dir)

    metadata = capture_metadata(
        {
            "protocol_id": "ICSHM2026-P2-S1-EPL-001",
            "stage": "gate_a_validation",
            "dataset_config_path": str(args.dataset_config),
            "dataset_config_sha256": config_hash,
        },
        repo_root=REPO_ROOT,
    )
    write_metadata_atomic(metadata, args.output_dir / "metadata.json")

    print(f"Gate A validation complete. usable_frame_ids={len(report.usable_frame_ids)}")
    print(f"Counts: {report.counts}")
    print(f"Wrote: {args.output_dir / 'validation.json'}, {args.output_dir / 'validation.md'}, {args.output_dir / 'metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
