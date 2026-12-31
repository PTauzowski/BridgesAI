#!/usr/bin/env python
r"""Per-view 5x5 confusion matrices of the baselines, rebuilt from the label PNG files of their packages (CPU only).

    python scripts/per_view_confusion.py --split-path splits/stage1_primary.json \
        --package <evaluation.json or package folder> [...] --output-dir <dir>

scripts/evaluate_package.py stores the confusion matrix pooled over a view set. For the per-view IoU (Figure 13) and the
class scores of the second split this script counts it per view: label PNG against the annotation in undistorted image
space, valid pixels only, rows = annotation. The sum over the views must equal the pooled matrix in evaluation.json;
check.tsv records this for every package. Output per package: <name>_<set>.csv (frame_id, confusion_5x5), with the name
taken from the path (method, seed, near bound or input).
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
SETS = ("val_interpolation", "val_extrapolation")


def name_from(path: Path) -> str:
    parts = [p for p in path.parts if p not in ("package", "evaluation.json")]
    keep = [p for p in parts[-4:] if not p.startswith("/")]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(keep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-path", type=Path, required=True)
    ap.add_argument("--package", type=Path, nargs="+", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    from PIL import Image
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    ds = load_dataset(resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig)))
    split = load_split(a.split_path if a.split_path.is_absolute() else REPO / a.split_path,
                       expected_manifest_sha256=ds.manifest.sha256)
    subset_of = {int(f): s for s in SETS for f in getattr(split, s)}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    gt_cache = {}
    checks = []
    for p in a.package:
        ev = p if p.name == "evaluation.json" else p.parent / "evaluation.json" if p.name == "package" else p / "evaluation.json"
        pkg = ev.parent / "package"
        meta = json.loads((pkg / "metadata.json").read_text())
        name = name_from(ev.parent)
        per = {s: [] for s in SETS}
        pooled = {s: np.zeros((5, 5), np.int64) for s in SETS}
        for v in meta["views"]:
            fid = int(v["input_image_id"])
            s = subset_of.get(fid)
            if s is None or not v.get("semantic_png"):
                continue
            if fid not in gt_cache:
                smp = ds.get(fid)
                gt_cache[fid] = (smp.semantic.numpy().astype(np.int64), smp.valid.numpy().astype(bool))
            gt, valid = gt_cache[fid]
            pred = np.asarray(Image.open(pkg / v["semantic_png"]), dtype=np.int64)
            cm = np.bincount(gt[valid] * 5 + pred[valid], minlength=25).reshape(5, 5)
            pooled[s] += cm
            per[s].append((fid, ";".join(str(int(x)) for x in cm.ravel())))
        stored = json.loads(ev.read_text())["measured"] if ev.exists() else {}
        for s in SETS:
            with open(a.output_dir / f"{name}_{s.split('_')[1]}.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["frame_id", "confusion_5x5"]); w.writerows(sorted(per[s]))
            ref = stored.get(s, {}).get("confusion_matrix")
            checks.append({"package": str(pkg), "name": name, "set": s, "views": len(per[s]),
                           "pooled_matches_evaluation_json": None if ref is None else bool(np.array_equal(np.array(ref), pooled[s]))})
    with open(a.output_dir / "check.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, list(checks[0]), delimiter="\t"); w.writeheader(); w.writerows(checks)
    bad = [c for c in checks if c["pooled_matches_evaluation_json"] is False]
    print(f"{len(checks)} package/set entries, {len(bad)} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
