#!/usr/bin/env python
"""Write the held-out photographs (undistorted) for the 2D segmentation baseline ONLY. CPU only.

    python scripts/export_heldout_photos.py --output-dir <dir> --export-dir $EXPORT

SegFormer on the photographs is an upper reference: it sees the held-out photograph, which no method that renders the
view has. These images must never reach a training run, so the script refuses an output folder inside the baseline
export and writes images only, no labels.
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

EVAL_SETS = ("val_interpolation", "val_extrapolation")


def main() -> int:
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.utils.config import DatasetConfig, load_config, resolve_config

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, default=None,
                        help="the baseline training export; the output may not lie inside it")
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--split-path", type=Path, default=REPO_ROOT / "splits/stage1_primary.json")
    args = parser.parse_args()

    out = args.output_dir.resolve()
    if args.export_dir is not None:
        export = args.export_dir.resolve()
        if out == export or export in out.parents:
            raise SystemExit(f"refusing: {out} lies inside the training export {export}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    dataset = load_dataset(cfg)
    split = load_split(args.split_path, expected_manifest_sha256=dataset.manifest.sha256)
    ids = {s: sorted(int(f) for f in getattr(split, s)) for s in EVAL_SETS}
    for fid in sorted(f for v in ids.values() for f in v):
        rgb = dataset.get(fid).rgb
        arr = (rgb.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(out / f"{fid}.png")
    (out / "README.txt").write_text(
        "Held-out photographs (undistorted, original K) for the 2D segmentation baseline's oracle-input\n"
        "variant ONLY. Never train on this directory.\n")
    (out / "eval_images_record.json").write_text(json.dumps(
        {"split_id": split.split_id, "split_sha256": split.sha256, "dataset_manifest_sha256": dataset.manifest.sha256,
         "subsets": ids, "content": "RGB only, no labels, no masks"}, indent=2) + "\n")
    print(f"wrote {sum(len(v) for v in ids.values())} held-out images -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
