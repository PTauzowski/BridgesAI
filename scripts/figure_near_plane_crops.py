#!/usr/bin/env python
"""Figure 6: the two held-out views closest to the structure at the near planes 0.05, 0.10, 0.185 (rule) and 0.20 (RGB
model, seed 29). CPU only; it reads the renders written by runners/05_evaluate_near_planes.sh.

    python scripts/figure_near_plane_crops.py --eval $RUNS/ours/rgb_s29/eval --out <dir>

Crop (per view, the same for every column): 440 x 330 pixels around the place where the images change most between the
rule value and 0.20, that is, the densest area of annotated structural pixels whose colour changes by more than 0.1
(mean absolute over RGB, after a 31-pixel box filter). The first column is the photograph, with the full view as an
inset. The PSNR over the structural pixels of the whole view and of the crop is written to the TSV file.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
PLANES = (("0.05", "0.05"), ("0.1", "0.10"), ("0.184914", "0.185 (rule)"), ("0.2", "0.20"))
VIEWS = ((2, "val_extrapolation"), (3, "val_interpolation"))
CW, CH = 440, 330


def psnr(a, b, m):
    if m.sum() == 0:
        return float("nan")
    return float(-10 * np.log10(max(((a - b) ** 2)[m].mean(), 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from PIL import Image
    from scipy.ndimage import uniform_filter
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from icshm.data.dataset import load_dataset
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    ds = load_dataset(resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig)))
    fig, axes = plt.subplots(len(VIEWS), 1 + len(PLANES), figsize=(12, 2.05 * len(VIEWS) + 0.3), squeeze=False)
    rows = []
    for i, (f, st) in enumerate(VIEWS):
        s = ds.get(f)
        photo = s.rgb.permute(1, 2, 0).numpy()
        valid = s.valid.numpy().astype(bool)
        struct = valid & (s.semantic.numpy() > 0)
        ren = {p: np.asarray(Image.open(a.eval / f"rgb_near{p}" / st / "renders" / str(f) / "prediction.png").convert("RGB")).astype(np.float32) / 255
               for p, _ in PLANES}
        ch = (np.abs(ren["0.2"] - ren["0.184914"]).mean(-1) > 0.1) & struct
        dens = uniform_filter(ch.astype(np.float32), 31)
        cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
        H, W = struct.shape
        y0 = int(min(max(cy - CH // 2, 0), H - CH)); x0 = int(min(max(cx - CW // 2, 0), W - CW))
        crop = (slice(y0, y0 + CH), slice(x0, x0 + CW))
        cm = np.zeros_like(struct); cm[crop] = True
        ax = axes[i, 0]
        ax.imshow(np.clip(photo[crop], 0, 1))
        ins = ax.inset_axes([0.64, 0.64, 0.36, 0.36])
        ins.imshow(np.clip(photo[::4, ::4], 0, 1)); ins.add_patch(Rectangle((x0 / 4, y0 / 4), CW / 4, CH / 4, fill=False, ec="yellow", lw=1))
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor("white")
        ax.set_ylabel(f"view {f}\n({'extrap.' if 'extra' in st else 'interp.'})", fontsize=8)
        if i == 0:
            ax.set_title("photograph", fontsize=9)
        for j, (p, lab) in enumerate(PLANES, 1):
            ax = axes[i, j]
            ax.imshow(ren[p][crop])
            if i == 0:
                ax.set_title(f"near {lab}", fontsize=9)
            rows.append({"view": f, "set": st, "near": p, "crop_x0": x0, "crop_y0": y0, "crop_w": CW, "crop_h": CH,
                         "structure_psnr_view_db": f"{psnr(ren[p], photo, struct[..., None].repeat(3, 2)):.3f}",
                         "structure_psnr_crop_db": f"{psnr(ren[p], photo, (struct & cm)[..., None].repeat(3, 2)):.3f}",
                         "structure_px_view": int(struct.sum()), "structure_px_crop": int((struct & cm).sum())})
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.4)
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "near_crops_views_2_3.pdf", dpi=300); fig.savefig(a.out / "near_crops_views_2_3.png", dpi=300)
    with open(a.out / "near_crops_views_2_3.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(open(a.out / "near_crops_views_2_3.tsv").read())


if __name__ == "__main__":
    main()
