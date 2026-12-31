#!/usr/bin/env python
"""Automatic check of the edges of the two models against the annotated outlines (Section 4.5). CPU only.

    python scripts/edge_recall.py --maps <dir of render_views.py maps> --out <file.tsv>

For the 60 held-out views, the three seeds and both models, edges are found in the render WITHOUT using any label:
  texture edges   Canny on the grey render (sigma 2);
  depth edges     Sobel magnitude of the log expected depth above 0.08, skeletonised.
Their union is limited to a band of 15 px around the annotated structure and compared with the annotated outline: class
changes among background, deck, tower and foundation, without the pixels within 2 px of a cable or of an invalid pixel.
Reported: recall of the outline within 2 and 4 px of an edge, precision of the edges inside the band, and the recall of
the depth edges alone. Canny on the photograph gives the reference values. The functions `traced` and `maps_for` are also
used by scripts/boundary_traces.py.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
STRUCT = (1, 3, 4)


def load():
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    ds = load_dataset(resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig)))
    split = load_split(REPO / "splits/stage1_primary.json", expected_manifest_sha256=ds.manifest.sha256)
    return ds, split


def traced(rgb_u8, depth):
    from skimage.feature import canny
    from skimage.filters import sobel
    from skimage.morphology import skeletonize
    grey = rgb_u8.astype(np.float32).mean(-1) / 255.0
    tex = canny(grey, sigma=2.0)
    ld = np.log(np.clip(depth.astype(np.float32), 1e-3, None))
    dep = skeletonize(sobel(ld) > 0.08)
    return tex, dep


def gt_boundary(sem, valid):
    from scipy.ndimage import binary_dilation
    s = np.where(sem == 2, -1, sem)
    b = np.zeros(sem.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        a1 = s[: s.shape[0] - dy, : s.shape[1] - dx]; a2 = s[dy:, dx:]
        d = (a1 != a2) & (a1 >= 0) & (a2 >= 0)
        b[: s.shape[0] - dy, : s.shape[1] - dx] |= d
    bad = binary_dilation((sem == 2) | ~valid, iterations=2)
    return b & ~bad


def band(sem):
    from scipy.ndimage import binary_dilation
    return binary_dilation(np.isin(sem, STRUCT), iterations=15)


def maps_for(maps, model, f):
    from PIL import Image
    d = maps / model
    rgb = np.asarray(Image.open(d / f"{f}_rgb.png").convert("RGB"))
    z = np.load(d / f"{f}_depth_alpha.npz")
    return rgb, z["depth"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from scipy.ndimage import distance_transform_edt
    from skimage.feature import canny
    ds, split = load()
    acc = {}
    for st in ("val_interpolation", "val_extrapolation"):
        for f in getattr(split, st):
            s = ds.get(f); sem = s.semantic.numpy(); valid = s.valid.numpy().astype(bool)
            gb = gt_boundary(sem, valid)
            if gb.sum() == 0:
                continue
            bnd = band(sem) & valid; dgb = distance_transform_edt(~gb)
            cands = {"photo_canny": (canny(s.rgb.mean(0).numpy(), sigma=2.0), None)}
            for m in ("rgb", "joint"):
                for sd in (17, 29, 43):
                    if (a.maps / f"{m}_s{sd}" / f"{f}_rgb.png").exists():
                        rgb, depth = maps_for(a.maps, f"{m}_s{sd}", f)
                        cands[f"{m}_s{sd}"] = traced(rgb, depth)
            for name, (tex, dep) in cands.items():
                e = (tex | dep) if dep is not None else tex
                e = e & bnd
                de = distance_transform_edt(~e)
                k = acc.setdefault((name, st), dict(gb=0, r2=0, r4=0, e=0, p2=0, p4=0, rd4=0, n=0))
                k["gb"] += int(gb.sum()); k["r2"] += int((de[gb] <= 2).sum()); k["r4"] += int((de[gb] <= 4).sum())
                k["e"] += int(e.sum()); k["p2"] += int((dgb[e] <= 2).sum()); k["p4"] += int((dgb[e] <= 4).sum())
                if dep is not None:
                    dd = distance_transform_edt(~(dep & bnd)); k["rd4"] += int((dd[gb] <= 4).sum())
                k["n"] += 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fo:
        w = csv.writer(fo, delimiter="\t")
        w.writerow(["edges", "set", "views", "recall_2px", "recall_4px", "precision_2px", "precision_4px",
                    "recall_4px_depth_edges_only", "gt_boundary_px", "traced_px_in_band"])
        for (name, st), k in sorted(acc.items()):
            w.writerow([name, st, k["n"], f"{k['r2']/k['gb']:.4f}", f"{k['r4']/k['gb']:.4f}", f"{k['p2']/max(k['e'],1):.4f}",
                        f"{k['p4']/max(k['e'],1):.4f}", f"{k['rd4']/k['gb']:.4f}" if name != "photo_canny" else "",
                        k["gb"], k["e"]])
    print(open(a.out).read())


if __name__ == "__main__":
    main()
