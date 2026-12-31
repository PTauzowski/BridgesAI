#!/usr/bin/env python3
"""Table 11: paired PSNR, SSIM and LPIPS differences between our models and the other methods, with bootstrap intervals.

    python scripts/bootstrap_intervals.py --per-view <dir of collect_per_view.py> --output-dir <dir>

Input: <method>_s<seed>_<set>.csv (frame_id, psnr, ssim, lpips), 30 views per file. For every comparison "ours minus
other", view set and metric, the per-view differences are paired by view and seed, and four 95 % percentile intervals of
the mean difference are computed (10,000 resamples, generator seed 0):

  iid90     the 90 view-seed pairs resampled independently
  view30    the 30 views resampled, each with its three seeds (the interval used in the text)
  group     groups of consecutive held-out frames resampled, with their three seeds
  mbb5      circular blocks of five views in flight order

Output: paired_intervals.tsv and groups.tsv.
"""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

SEEDS = (17, 29, 43)
SETS = ("interpolation", "extrapolation")
METRICS = ("psnr", "ssim", "lpips")
OURS = ("rgb_near0.2", "joint_near0.2")
OTHERS = (
    "joint_near0.2", "plain_near0.2", "gaussian_grouping",
    "nerfacto_axial0.2", "nerfacto-noapp_axial0.2", "semantic-nerf_axial0.2", "semantic-nerf-noapp_axial0.2",
    "nerfacto_const0.2", "nerfacto-noapp_const0.2", "semantic-nerf_const0.2", "semantic-nerf-noapp_const0.2",
)
N_BOOT = 10_000


PER_VIEW = Path(".")  # set in main


def load(method, seed, view_set):
    with open(PER_VIEW / f"{method}_s{seed}_{view_set}.csv") as handle:
        return {int(r["frame_id"]): {m: float(r[m]) for m in METRICS} for r in csv.DictReader(handle)}


def groups_of(frames):
    """Consecutive frame ids form one group."""
    out, current = [], [frames[0]]
    for f in frames[1:]:
        if f == current[-1] + 1:
            current.append(f)
        else:
            out.append(current)
            current = [f]
    out.append(current)
    return out


def interval(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return lo, hi


def main():
    global PER_VIEW
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-view", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    PER_VIEW = args.per_view
    rng = np.random.default_rng(0)
    rows, group_rows = [], []
    for view_set in SETS:
        frames = sorted(load(OURS[0], SEEDS[0], view_set))
        groups = groups_of(frames)
        index = {f: i for i, f in enumerate(frames)}
        group_idx = [np.array([index[f] for f in g]) for g in groups]
        for gi, g in enumerate(groups):
            group_rows.append((view_set, gi, len(g), " ".join(map(str, g))))
        n = len(frames)
        draw_iid = rng.integers(0, n * len(SEEDS), size=(N_BOOT, n * len(SEEDS)))
        draw_view = rng.integers(0, n, size=(N_BOOT, n))
        draw_group = rng.integers(0, len(groups), size=(N_BOOT, len(groups)))
        block = 5
        draw_start = rng.integers(0, n, size=(N_BOOT, n // block))
        for ours, other in itertools.product(OURS, OTHERS):
            if ours == other or (ours == "joint_near0.2" and other == "plain_near0.2"):
                continue
            a = {s: load(ours, s, view_set) for s in SEEDS}
            b = {s: load(other, s, view_set) for s in SEEDS}
            for metric in METRICS:
                d = np.array([[a[s][f][metric] - b[s][f][metric] for s in SEEDS] for f in frames])  # [views, seeds]
                flat, per_view = d.reshape(-1), d.mean(axis=1)
                iid = flat[draw_iid].mean(axis=1)
                view = per_view[draw_view].mean(axis=1)
                sums = np.array([d[g].sum() for g in group_idx])
                counts = np.array([d[g].size for g in group_idx])
                grp = sums[draw_group].sum(axis=1) / counts[draw_group].sum(axis=1)
                offsets = (draw_start[:, :, None] + np.arange(block)[None, None, :]) % n
                mbb = per_view[offsets.reshape(N_BOOT, -1)].mean(axis=1)
                row = [ours, other, view_set, metric, f"{flat.mean():.4f}"]
                for samples in (iid, view, grp, mbb):
                    lo, hi = interval(samples)
                    row += [f"{lo:.4f}", f"{hi:.4f}"]
                row += [len(groups), int((per_view > 0).sum())]  # positive = ours higher (worse for LPIPS)
                rows.append(row)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "paired_intervals.tsv", "w", newline="") as handle:
        w = csv.writer(handle, delimiter="\t")
        w.writerow(["ours", "other", "set", "metric", "mean_diff", "iid90_lo", "iid90_hi", "view30_lo", "view30_hi",
                    "group_lo", "group_hi", "mbb5_lo", "mbb5_hi", "n_groups", "views_with_positive_diff_of_30"])
        w.writerows(rows)
    with open(out / "groups.tsv", "w", newline="") as handle:
        w = csv.writer(handle, delimiter="\t")
        w.writerow(["set", "group", "n_views", "frames"])
        w.writerows(group_rows)


if __name__ == "__main__":
    main()
