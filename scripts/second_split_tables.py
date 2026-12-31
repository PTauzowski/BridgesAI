#!/usr/bin/env python3
r"""Tables of the second split (Table 13) from the collected per-view files. CPU only.

    python scripts/second_split_tables.py --collected <dir of collect_second_split.py> \
        --confusion <dir of per_view_confusion.py> --output-dir <dir>

  summary.tsv     mean over the seeds of every method and render setting, per view set
  per_group.tsv   pooled PSNR per acquisition group (consecutive frames of one flight path), method and setting
  paired.tsv      two-model system (images of the RGB model, labels of the joint model) minus every other method:
                  differences of pooled PSNR and mIoU, recomputed inside each bootstrap resample from summed squared
                  errors and confusion matrices, resampling views (all seeds of a view together) or whole acquisition
                  groups, and the range when one group is left out
Compared settings, fixed before the training: near plane 0.19494 for our models (0.2 of the first split in the units of
this split), the matching ray bound (axial0.19494) for the NeRFs, the native renderer of Gaussian Grouping.
SegFormer predicts labels only, so its scores are in results.tsv of the collected files.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "splits" / "revision_split_b.json"
SETS = ("interpolation", "extrapolation")
PRIMARY = {"plain": "near0.19494", "rgb": "near0.19494", "joint": "near0.19494",
           "nerfacto": "axial0.19494", "nerfacto-noapp": "axial0.19494",
           "semantic-nerf": "axial0.19494", "semantic-nerf-noapp": "axial0.19494",
           "gaussian-grouping": "native"}
LABEL_METHODS = ("joint", "semantic-nerf", "semantic-nerf-noapp", "gaussian-grouping")


def parse_conf(text: str):
    v = [float(x) for x in text.split(";")]
    assert len(v) == 25
    return v


def ious(conf):
    """Per-class IoU of classes 1..4 from a flattened 5x5 confusion (rows ground truth)."""
    out = {}
    for c in range(1, 5):
        tp = conf[c * 5 + c]
        gt = sum(conf[c * 5 + k] for k in range(5))
        pr = sum(conf[k * 5 + c] for k in range(5))
        den = gt + pr - tp
        out[c] = tp / den if den > 0 else float("nan")
    return out


def miou(conf):
    v = [x for x in ious(conf).values() if not math.isnan(x)]
    return sum(v) / len(v)


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def load(res, confusion):
    """data[(method, render, seed, set)][frame] = dict(psnr, ssim, lpips, px, sse, conf)"""
    data = defaultdict(dict)
    for f in sorted((res / "per_view").glob("*.csv")):
        stem = f.stem
        vs = stem.rsplit("_", 1)[1]
        rest = stem.rsplit("_", 1)[0]
        seed = int(rest.rsplit("_s", 1)[1])
        mr = rest.rsplit("_s", 1)[0]
        method, render = mr.rsplit("_", 1)
        key = (method, render, seed, vs)
        for r in csv.DictReader(open(f)):
            px = float(r["valid_px"])
            data[key][int(r["frame_id"])] = dict(
                psnr=float(r["psnr"]), ssim=float(r["ssim"]), lpips=float(r["lpips"]), px=px,
                sse=float(r["mse"]) * px,
                conf=parse_conf(r["confusion_5x5"]) if r.get("confusion_5x5") else None)
    if confusion:
        for f in sorted(confusion.glob("*.csv")):
            # ...baselines_<method>_s<seed>[_<bound>]_<set>.csv
            m = re.search(r"baselines_(.+?)_s(\d+)(?:_(.+))?_(interpolation|extrapolation)$", f.stem)
            if not m:
                continue
            method, seed, render, vs = m.group(1), m.group(2), m.group(3) or "native", m.group(4)
            key = (method, render, int(seed), vs)
            if key not in data or method not in LABEL_METHODS:   # nerfacto has no labels
                continue
            for r in csv.DictReader(open(f)):
                fr = int(r["frame_id"])
                if fr in data[key] and data[key][fr]["conf"] is None:
                    data[key][fr]["conf"] = parse_conf(r["confusion_5x5"])
    return data


def pooled_psnr(recs):
    sse = sum(r["sse"] for r in recs)
    px = sum(r["px"] for r in recs)
    return 10 * math.log10(px / sse)


def pooled_conf(recs):
    c = [0.0] * 25
    for r in recs:
        if r["conf"] is not None:
            c = add(c, r["conf"])
    return c


def pct(v, q):
    v = sorted(v)
    i = q * (len(v) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collected", type=Path, required=True, help="output folder of collect_second_split.py")
    ap.add_argument("--confusion", type=Path, default=None, help="output folder of per_view_confusion.py for the baselines")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261224)
    a = ap.parse_args()
    data = load(a.collected, a.confusion)
    split = json.load(open(SPLIT))
    group = {int(k): v["acquisition_group"] for k, v in split["frames"].items()}
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    seeds = sorted({k[2] for k in data})
    keys = sorted({(k[0], k[1]) for k in data})

    # ---- summary: seed means ------------------------------------------------------------------
    with open(out / "summary.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["method", "render", "set", "seeds", "pooled_psnr", "ssim", "lpips", "min_view_psnr",
                    "views_below_12dB", "views_below_15dB", "views_below_18dB", "structural_miou",
                    "cable_iou", "deck_iou", "tower_iou", "foundation_iou", "per_seed_pooled_psnr"])
        for m, rd in keys:
            for vs in SETS:
                ss = [s for s in seeds if (m, rd, s, vs) in data]
                if not ss:
                    continue
                P, S, L, MI, CI = [], [], [], [], defaultdict(list)
                mn, b12, b15, b18 = 99.0, 0, 0, 0
                for s in ss:
                    recs = list(data[(m, rd, s, vs)].values())
                    P.append(pooled_psnr(recs))
                    S.append(sum(r["ssim"] for r in recs) / len(recs))
                    L.append(sum(r["lpips"] for r in recs) / len(recs))
                    mn = min(mn, min(r["psnr"] for r in recs))
                    b12 += sum(r["psnr"] < 12 for r in recs)
                    b15 += sum(r["psnr"] < 15 for r in recs)
                    b18 += sum(r["psnr"] < 18 for r in recs)
                    if all(r["conf"] is not None for r in recs):
                        c = pooled_conf(recs)
                        MI.append(miou(c))
                        for cl, v in ious(c).items():
                            CI[cl].append(v)
                mean = lambda v: sum(v) / len(v) if v else float("nan")
                w.writerow([m, rd, vs, " ".join(map(str, ss)), f"{mean(P):.3f}", f"{mean(S):.4f}", f"{mean(L):.4f}",
                            f"{mn:.2f}", b12, b15, b18, f"{mean(MI):.4f}", f"{mean(CI[2]):.4f}", f"{mean(CI[1]):.4f}",
                            f"{mean(CI[3]):.4f}", f"{mean(CI[4]):.4f}", " ".join(f"{p:.2f}" for p in P)])

    # ---- per acquisition group ---------------------------------------------------------------
    with open(out / "per_group.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["method", "render", "set", "group", "views", "frames", "pooled_psnr_seed_mean", "per_seed"])
        for m, rd in keys:
            for vs in SETS:
                ss = [s for s in seeds if (m, rd, s, vs) in data]
                if not ss:
                    continue
                frames = sorted(data[(m, rd, ss[0], vs)])
                for g in sorted({group[f] for f in frames}):
                    fr = [f for f in frames if group[f] == g]
                    P = [pooled_psnr([data[(m, rd, s, vs)][f] for f in fr]) for s in ss]
                    w.writerow([m, rd, vs, g, len(fr), f"{fr[0]}-{fr[-1]}", f"{sum(P) / len(P):.3f}",
                                " ".join(f"{p:.2f}" for p in P)])

    # ---- paired differences: two-model system minus each method ------------------------------
    rng = random.Random(a.seed)
    rows = []
    ref_rgb, ref_lab = ("rgb", PRIMARY["rgb"]), ("joint", PRIMARY["joint"])
    for m, rd in sorted(PRIMARY.items()):
        if m == "rgb":
            continue
        for vs in SETS:
            ss = [s for s in seeds if (m, rd, s, vs) in data and ref_rgb + (s, vs) in data]
            if not ss:
                continue
            frames = sorted(data[ref_rgb + (ss[0], vs)])
            groups = sorted({group[f] for f in frames})

            def stat(sel, with_labels):
                # mean over seeds of (pooled over the selected views) difference
                dp, dm, dc = [], [], []
                for s in ss:
                    A = [data[ref_rgb + (s, vs)][f] for f in sel]
                    B = [data[(m, rd, s, vs)][f] for f in sel]
                    dp.append(pooled_psnr(A) - pooled_psnr(B))
                    if with_labels:
                        ca = pooled_conf([data[ref_lab + (s, vs)][f] for f in sel])
                        cb = pooled_conf(B)
                        dm.append(miou(ca) - miou(cb))
                        dc.append(ious(ca)[2] - ious(cb)[2])
                mean = lambda v: sum(v) / len(v) if v else float("nan")
                return mean(dp), mean(dm), mean(dc)

            lab = m in LABEL_METHODS and m != "joint" and all(
                r["conf"] is not None for s in ss for r in data[(m, rd, s, vs)].values())
            point = stat(frames, lab)
            bv, bg = [], []
            for _ in range(a.resamples):
                bv.append(stat([rng.choice(frames) for _ in frames], lab))
                gs = [rng.choice(groups) for _ in groups]
                bg.append(stat([f for g in gs for f in frames if group[f] == g], lab))
            loo = [stat([f for f in frames if group[f] != g], lab) for g in groups]
            for name, idx in (("pooled_psnr_dB", 0), ("structural_miou", 1), ("cable_iou", 2)):
                if idx and not lab:
                    continue
                rows.append([m, rd, vs, name, " ".join(map(str, ss)), len(frames), len(groups), f"{point[idx]:+.4f}",
                             f"{pct([b[idx] for b in bv], .025):+.4f}", f"{pct([b[idx] for b in bv], .975):+.4f}",
                             f"{pct([b[idx] for b in bg], .025):+.4f}", f"{pct([b[idx] for b in bg], .975):+.4f}",
                             f"{min(l[idx] for l in loo):+.4f}", f"{max(l[idx] for l in loo):+.4f}"])
    with open(out / "paired.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["method", "render", "set", "measure", "seeds", "views", "groups", "two_model_minus_method",
                    "ci95_views_lo", "ci95_views_hi", "ci95_groups_lo", "ci95_groups_hi",
                    "leave_one_group_out_min", "leave_one_group_out_max"])
        w.writerows(rows)
    print("seeds:", seeds)
    print("wrote", out)


if __name__ == "__main__":
    main()
