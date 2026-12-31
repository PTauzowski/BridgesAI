#!/usr/bin/env python
"""Where are cable pixels lost? Edge and interior of the annotated cable region, and thin members against the sky and
water between them (Section 4.6.1). CPU only, no manual masks needed.

    python scripts/cable_band.py --label-dir name=<folder of <frame>.png label maps> [...] --out <file.tsv>

Reference: the annotated cable region (class 2) and the validity mask of the 60 held-out views (undistorted):
  b2 / b2_4: cable pixels within 2 px / 2-4 px of the edge of the region; interior: farther than 4 px;
  inside the interior, MEMBER-LIKE pixels: a ridge filter (skimage.filters.sato, dark and bright ridges, sigma 1-3 px)
  on the grey photograph above the 90th percentile of its response in that view's interior; the rest of the interior is
  mostly sky and water between the members.
Per model and view set: recall of the cable class in each part, and false cable outside the region within 4 px and
farther away, relative to the area of the region.
"""
import argparse, csv, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label-dir", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from PIL import Image
    from scipy.ndimage import distance_transform_edt
    from skimage.filters import sato
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    ds = load_dataset(resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig)))
    split = load_split(REPO / "splits/stage1_primary.json", expected_manifest_sha256=ds.manifest.sha256)
    models = dict(x.split("=", 1) for x in a.label_dir)
    parts = ("b2", "b2_4", "interior_member", "interior_other")
    acc = {}
    for st in ("val_interpolation", "val_extrapolation"):
        for f in getattr(split, st):
            s = ds.get(f); valid = s.valid.numpy().astype(bool); gt = s.semantic.numpy() == 2
            if not (gt & valid).any():
                continue
            d_in = distance_transform_edt(gt)          # distance of a cable pixel to the nearest non-cable pixel
            d_out = distance_transform_edt(~gt)        # distance of a non-cable pixel to the envelope
            grey = s.rgb.mean(0).numpy()
            interior = gt & (d_in > 4) & valid
            r = sato(grey, sigmas=(1, 2, 3), black_ridges=True) + sato(grey, sigmas=(1, 2, 3), black_ridges=False)
            thr = np.percentile(r[interior], 90) if interior.any() else np.inf
            masks = {"b2": gt & (d_in <= 2) & valid, "b2_4": gt & (d_in > 2) & (d_in <= 4) & valid,
                     "interior_member": interior & (r >= thr), "interior_other": interior & (r < thr)}
            near_out = (~gt) & (d_out <= 4) & valid; far_out = (~gt) & (d_out > 4) & valid
            for name, ddir in models.items():
                p = Path(ddir) / f"{f}.png"
                if not p.exists():
                    continue
                pr = np.asarray(Image.open(p)) == 2
                k = acc.setdefault((name, st), {q: [0, 0] for q in parts} | {"fa_near": 0, "fa_far": 0, "env": 0})
                for q in parts:
                    k[q][0] += int((pr & masks[q]).sum()); k[q][1] += int(masks[q].sum())
                k["fa_near"] += int((pr & near_out).sum()); k["fa_far"] += int((pr & far_out).sum()); k["env"] += int((gt & valid).sum())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fo:
        w = csv.writer(fo, delimiter="\t")
        w.writerow(["model", "set"] + [f"recall_{q}" for q in parts] + [f"px_{q}" for q in parts] + ["false_alarm_within_4px_share_of_envelope", "false_alarm_beyond_4px_share_of_envelope"])
        for (name, st), k in sorted(acc.items()):
            w.writerow([name, st] + [f"{k[q][0] / k[q][1]:.4f}" if k[q][1] else "" for q in parts] + [k[q][1] for q in parts]
                       + [f"{k['fa_near'] / k['env']:.4f}", f"{k['fa_far'] / k['env']:.4f}"])
    print(open(a.out).read())


if __name__ == "__main__":
    main()
