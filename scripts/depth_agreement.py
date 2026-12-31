#!/usr/bin/env python
"""Depth agreement of the RGB model and the joint model (Section 4.5). CPU only, from the maps of
`render_views.py maps` (near plane 0.2, 60 held-out views, seeds 17, 29, 43).

    python scripts/depth_agreement.py --maps <dir> --out <file.tsv>
    python scripts/depth_agreement.py --maps <dir> --out <file.tsv> --ordering-out <file.tsv>   # occlusion order

<model>/<frame>_depth_alpha.npz holds the expected depth along the optical axis (gsplat's RGB+ED channel, already
divided by the accumulated opacity) and the accumulated opacity. Units x 830 m.
Per seed, view set and annotated class, pooled over the pixels of all views:
  region all / interior   valid pixels of the class / those at least 3 px from the nearest pixel of another class;
  depth            where both models have an opacity above 0.5: median and 95th percentile of |d_RGB - d_joint| in
                   metres and in per cent of the mean depth, signed median (positive: the RGB surface lies behind);
  surface change   share of these pixels with a relative difference above 10 % and above 25 %;
  opacity          shares of pixels that only one model covers, 1st percentile of the opacity, share below 0.99.
Rows `seed = mean` give the mean and `seed = range` the minimum and maximum over the three seeds.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
CLASSES = {1: "deck", 2: "cable", 3: "tower", 4: "foundation"}
M = 830.0
SETS = ("val_interpolation", "val_extrapolation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--interior-px", type=float, default=3.0)
    ap.add_argument("--opacity", type=float, default=0.5)
    ap.add_argument("--ordering-out", type=Path, default=None,
                    help="also (only) write the depth-ordering agreement at class boundaries to this TSV")
    a = ap.parse_args()
    if a.ordering_out:
        return ordering(a)
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig))
    ds = load_dataset(cfg)
    split = load_split(REPO / "splits/stage1_primary.json", expected_manifest_sha256=ds.manifest.sha256)
    gt = {}
    for st in SETS:
        for f in getattr(split, st):
            s = ds.get(f)
            lab, val = s.semantic.numpy(), s.valid.numpy().astype(bool)
            reg = {}
            for c in CLASSES:
                mk = lab == c
                reg[(c, "all")] = mk & val
                reg[(c, "interior")] = (distance_transform_edt(mk) >= a.interior_px) & val
            gt[(st, f)] = reg
    T = a.opacity
    rows = []
    for seed in (17, 29, 43):
        acc = {}
        for (st, f), reg in gt.items():
            zr = np.load(a.maps / f"rgb_s{seed}" / f"{f}_depth_alpha.npz")
            zj = np.load(a.maps / f"joint_s{seed}" / f"{f}_depth_alpha.npz")
            dr, ar = zr["depth"].astype(np.float32), zr["alpha"].astype(np.float32)
            dj, aj = zj["depth"].astype(np.float32), zj["alpha"].astype(np.float32)
            for (c, region), mk in reg.items():
                if not mk.any():
                    continue
                r_op, j_op = ar[mk] > T, aj[mk] > T
                both = r_op & j_op
                x, y = dr[mk][both], dj[mk][both]
                for sset in (st, "heldout"):
                    e = acc.setdefault((sset, c, region), {"n": 0, "r_only": 0, "j_only": 0, "neither": 0, "dr": [], "dj": [],
                                                            "ar": [], "aj": []})
                    e["n"] += int(mk.sum()); e["r_only"] += int((r_op & ~j_op).sum())
                    e["j_only"] += int((j_op & ~r_op).sum()); e["neither"] += int((~r_op & ~j_op).sum())
                    e["dr"].append(x); e["dj"].append(y)
                    e["ar"].append(ar[mk][::7]); e["aj"].append(aj[mk][::7])
        for (sset, c, region), e in sorted(acc.items()):
            x, y = np.concatenate(e["dr"]).astype(np.float64), np.concatenate(e["dj"]).astype(np.float64)
            diff = x - y; ad = np.abs(diff) * M; rel = 100 * np.abs(diff) / ((x + y) / 2)
            rows.append({"seed": seed, "set": sset, "class": CLASSES[c], "region": region, "class_px": e["n"],
                         "both_opaque_px": len(x), "both_opaque_share": e["n"] and len(x) / e["n"],
                         "median_abs_diff_m": np.median(ad), "p95_abs_diff_m": np.percentile(ad, 95),
                         "median_abs_diff_pct": np.median(rel), "p95_abs_diff_pct": np.percentile(rel, 95),
                         "signed_median_rgb_minus_joint_m": np.median(diff) * M,
                         "median_depth_m": np.median((x + y) / 2) * M,
                         "rgb_only_opaque_share": e["r_only"] / e["n"], "joint_only_opaque_share": e["j_only"] / e["n"],
                         "neither_opaque_share": e["neither"] / e["n"],
                         "share_rel_diff_above_10pct": float((rel > 10).mean()), "share_rel_diff_above_25pct": float((rel > 25).mean()),
                         "opacity_rgb_p1": float(np.percentile(np.concatenate(e["ar"]), 1)),
                         "opacity_joint_p1": float(np.percentile(np.concatenate(e["aj"]), 1)),
                         "share_opacity_rgb_below_0.99": float((np.concatenate(e["ar"]) < 0.99).mean()),
                         "share_opacity_joint_below_0.99": float((np.concatenate(e["aj"]) < 0.99).mean())})
    num = [k for k in rows[0] if k not in ("seed", "set", "class", "region")]
    out = []
    for r in rows:
        out.append({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    for key in dict.fromkeys((r["set"], r["class"], r["region"]) for r in rows):
        rr = [r for r in rows if (r["set"], r["class"], r["region"]) == key]
        base = dict(zip(("set", "class", "region"), key))
        out.append({"seed": "mean", **base, **{k: f"{np.mean([r[k] for r in rr]):.4f}" for k in num}})
        out.append({"seed": "range", **base, **{k: f"{min(r[k] for r in rr):.4f}-{max(r[k] for r in rr):.4f}" for k in num}})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, ["seed", "set", "class", "region"] + num, delimiter="\t"); w.writeheader(); w.writerows(out)
    for r in out:
        if r["set"] == "heldout" and r["seed"] in ("mean", "range"):
            print("\t".join(str(r[k]) for k in ("seed", "class", "region", "both_opaque_share", "median_abs_diff_m",
                                                "p95_abs_diff_m", "median_abs_diff_pct", "signed_median_rgb_minus_joint_m",
                                                "rgb_only_opaque_share", "joint_only_opaque_share", "neither_opaque_share")))


PAIRS = [(1, 0), (2, 0), (3, 0), (4, 0), (1, 2), (1, 3), (1, 4), (2, 3), (3, 4)]
NAMES = {0: "background", 1: "deck", 2: "cable", 3: "tower", 4: "foundation"}


def ordering(a, band=(3, 8), win=17, step=0.05):
    """Occlusion order at annotated boundaries, without opacity. For every ground-truth boundary pixel between class A
    and class B (A pixel with a 4-neighbour of label B; valid pixels only), the depth of each side is the mean of the
    log expected depth over that side's pixels lying 3-8 px from the other region, inside a 17 x 17 px window centred
    on the boundary pixel (a local mean, computed with box filters). The nearer side is the side with the smaller
    depth. A boundary pixel is undetermined when the relative step |z_A - z_B| / ((z_A + z_B) / 2) is below 5 % in
    either model, or a side has no band pixel in the window. Otherwise the RGB model and the joint model agree when they
    name the same nearer side. Shares are of the boundary length (pixels on the A side), pooled over the views of a
    set; per seed, three-seed mean and range."""
    from scipy.ndimage import distance_transform_edt, uniform_filter
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig))
    ds = load_dataset(cfg)
    split = load_split(REPO / "splits/stage1_primary.json", expected_manifest_sha256=ds.manifest.sha256)
    geo = {}
    for st in SETS:
        for f in getattr(split, st):
            s = ds.get(f)
            lab, val = s.semantic.numpy(), s.valid.numpy().astype(bool)
            lab = np.where(val, lab, 255)
            g = {}
            for A, B in PAIRS:
                mA, mB = lab == A, lab == B
                if not mA.any() or not mB.any():
                    continue
                nb = np.zeros_like(mA)
                nb[:-1] |= mB[1:]; nb[1:] |= mB[:-1]; nb[:, :-1] |= mB[:, 1:]; nb[:, 1:] |= mB[:, :-1]
                bnd = mA & nb
                if bnd.sum() < 20:
                    continue
                dB, dA = distance_transform_edt(~mB), distance_transform_edt(~mA)
                sA = mA & (dB >= band[0]) & (dB <= band[1])
                sB = mB & (dA >= band[0]) & (dA <= band[1])
                g[(A, B)] = (bnd, sA.astype(np.float32), sB.astype(np.float32))
            geo[(st, f)] = g
    rows = []
    for seed in (17, 29, 43):
        acc = {}
        for (st, f), g in geo.items():
            side = {}
            for m in ("rgb", "joint"):
                z = np.load(a.maps / f"{m}_s{seed}" / f"{f}_depth_alpha.npz")["depth"].astype(np.float32)
                side[m] = np.log(np.clip(z, 1e-4, None))
            for (A, B), (bnd, sA, sB) in g.items():
                cA, cB = uniform_filter(sA, win)[bnd], uniform_filter(sB, win)[bnd]
                res = {}
                for m, lz in side.items():
                    zA = uniform_filter(lz * sA, win)[bnd] / np.maximum(cA, 1e-9)
                    zB = uniform_filter(lz * sB, win)[bnd] / np.maximum(cB, 1e-9)
                    eA, eB = np.exp(zA), np.exp(zB)
                    rel = np.abs(eA - eB) / ((eA + eB) / 2)
                    res[m] = (eA < eB, rel)
                ok = (cA > 0) & (cB > 0) & (res["rgb"][1] >= step) & (res["joint"][1] >= step)
                agree = ok & (res["rgb"][0] == res["joint"][0])
                for sset in (st, "heldout"):
                    e = acc.setdefault((sset, A, B), [0, 0, 0, 0, 0])
                    e[0] += int(bnd.sum()); e[1] += int(agree.sum()); e[2] += int((ok & ~agree).sum())
                    e[3] += int((ok & res["joint"][0]).sum()); e[4] += int((ok & res["rgb"][0]).sum())
        for (sset, A, B), e in sorted(acc.items()):
            n = e[0]
            rows.append({"seed": seed, "set": sset, "pair": f"{NAMES[A]}|{NAMES[B]}", "boundary_px": n,
                         "agree_share": e[1] / n, "disagree_share": e[2] / n, "undetermined_share": (n - e[1] - e[2]) / n,
                         "joint_says_first_nearer_share_of_determined": e[3] / max(e[1] + e[2], 1),
                         "rgb_says_first_nearer_share_of_determined": e[4] / max(e[1] + e[2], 1)})
    num = [k for k in rows[0] if k not in ("seed", "set", "pair")]
    out = [{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
    for key in dict.fromkeys((r["set"], r["pair"]) for r in rows):
        rr = [r for r in rows if (r["set"], r["pair"]) == key]
        out.append({"seed": "mean", "set": key[0], "pair": key[1], **{k: f"{np.mean([r[k] for r in rr]):.4f}" for k in num}})
        out.append({"seed": "range", "set": key[0], "pair": key[1],
                     **{k: f"{min(r[k] for r in rr):.4f}-{max(r[k] for r in rr):.4f}" for k in num}})
    with open(a.ordering_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["seed", "set", "pair"] + num, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(out)
    for r in out:
        if r["seed"] == "mean" and r["set"] == "heldout":
            print("\t".join(str(r[k]) for k in ("pair", "boundary_px", "agree_share", "disagree_share", "undetermined_share",
                                                "joint_says_first_nearer_share_of_determined")))


if __name__ == "__main__":
    main()
