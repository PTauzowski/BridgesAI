#!/usr/bin/env python
"""Figure 21: the joint model of the whole bridge (seed 29), coloured by the distance to the COLMAP cloud. CPU only.

    python scripts/bridge_distance_map.py --out <dir>

Points: every opaque (> 0.5) Gaussian of the joint model with a structural label (deck, cable, tower, foundation).
Distance: to the nearest point of the COLMAP dense cloud (328 training images), inside the box around the labelled
structure used by scripts/bridge_dimensions.py, in metres at 830 m per scene unit.
Figure: side view (along, up) and top view (along, across) in the principal frame of the deck, equal aspect, colour =
distance, clipped at 5 m. Points are drawn in ascending distance, so the farther ones lie on top. The drawn window and
the number of stray points outside it are written to bridge_distance_levels_window.txt.
Table: per class and over all, count, median, 90th and 95th percentile, share above 1, 2 and 5 m.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridge_dimensions as g  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opacity", type=float, default=0.5)
    ap.add_argument("--clip-m", type=float, default=5.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(g.REPO / "src"))
    from near_plane_rule import read_ply_xyz
    from icshm.data.dataset import load_dataset
    from icshm.geometry.cameras import normalize_scene, transform_points
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(g.REPO / "configs/dataset/icshm2026.yaml", DatasetConfig))
    tr = normalize_scene(load_dataset(cfg).cameras.cameras)
    m, op, cl = g.load_gaussians(g.CK["joint_s29"])
    k = op > a.opacity
    p, c = m[k], cl[k]
    col = transform_points(torch.from_numpy(read_ply_xyz(g.FUSED)), tr).numpy()
    struct = p[c >= 1]
    lo, hi = np.percentile(struct, 0.5, axis=0) - 0.05, np.percentile(struct, 99.5, axis=0) + 0.05
    inbox = lambda x: np.all((x >= lo) & (x <= hi), axis=1)
    tree = cKDTree(col[inbox(col)])
    sel = (c >= 1) & inbox(p)
    P, C = p[sel], c[sel]
    d = tree.query(P, k=1)[0] * g.M_PER_UNIT
    print(f"{sel.sum()} structural Gaussians in the box (of {(c >= 1).sum()} opaque structural)", flush=True)
    rows = []
    for name, mk in [("all", np.ones(len(d), bool))] + [(g.CLASSES[i], C == i) for i in (1, 2, 3, 4)]:
        x = d[mk]
        rows.append({"class": name, "n_gaussians": int(mk.sum()), "median_m": f"{np.median(x):.2f}",
                     "p90_m": f"{np.percentile(x, 90):.2f}", "p95_m": f"{np.percentile(x, 95):.2f}",
                     "share_above_1m": f"{(x > 1).mean():.4f}", "share_above_2m": f"{(x > 2).mean():.4f}",
                     "share_above_5m": f"{(x > 5).mean():.4f}"})
    with open(a.out / "bridge_distance_levels.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    print(open(a.out / "bridge_distance_levels.tsv").read())

    r = g.measure(p, c)
    fr = r["frame"]; c0 = np.array(fr["centre"])
    X = np.stack([(P - c0) @ np.array(fr[v]) for v in ("e1", "e2", "up")], 1) * g.M_PER_UNIT
    o = np.argsort(d)
    X, dd = X[o], np.minimum(d[o], a.clip_m)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    # drawn window: the bridge itself. Along: 0.2-99.8 % of the deck and tower points, +-30 m; up: 0.5-99.5 % of all points
    # inside that along range, +-10 m; across: 0.5-99.5 % of the deck and tower points inside it, +-15 m.
    # Stray structural Gaussians outside the window (inside the box)
    # stay in the table.
    Cs = C[o]
    dt = np.isin(Cs, (1, 3))
    xr = tuple(np.percentile(X[dt, 0], [0.2, 99.8]) + [-30, 30])
    ina = (X[:, 0] >= xr[0]) & (X[:, 0] <= xr[1])
    zr = tuple(np.percentile(X[ina, 2], [0.5, 99.5]) + [-10, 10])
    yr = tuple(np.percentile(X[ina & dt, 1], [0.5, 99.5]) + [-15, 15])
    win = ina & (X[:, 2] >= zr[0]) & (X[:, 2] <= zr[1]) & (X[:, 1] >= yr[0]) & (X[:, 1] <= yr[1])
    (a.out / "bridge_distance_levels_window.txt").write_text(
        f"along {xr[0]:.0f} to {xr[1]:.0f} m, across {yr[0]:.0f} to {yr[1]:.0f} m, up {zr[0]:.0f} to {zr[1]:.0f} m; "
        f"{(~win).sum()} of {len(win)} points ({(~win).mean():.2%}) lie outside it (not drawn, kept in the table); "
        f"their median distance {np.median(d[o][~win]):.2f} m\n")
    print(open(a.out / "bridge_distance_levels_window.txt").read())
    dw, cw = d[o][win], Cs[win]
    with open(a.out / "bridge_distance_levels.tsv", "a", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
        for name, mk in [("all", np.ones(len(dw), bool))] + [(g.CLASSES[i], cw == i) for i in (1, 2, 3, 4)]:
            x = dw[mk]
            w.writerow({"class": f"{name} (drawn window)", "n_gaussians": int(mk.sum()), "median_m": f"{np.median(x):.2f}",
                        "p90_m": f"{np.percentile(x, 90):.2f}", "p95_m": f"{np.percentile(x, 95):.2f}",
                        "share_above_1m": f"{(x > 1).mean():.4f}", "share_above_2m": f"{(x > 2).mean():.4f}",
                        "share_above_5m": f"{(x > 5).mean():.4f}"})
    W = 7.2
    h_side, h_top = W * np.ptp(zr) / np.ptp(xr), W * np.ptp(yr) / np.ptp(xr)
    fig = plt.figure(figsize=(W + 0.9, h_side + h_top + 1.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[np.ptp(zr), np.ptp(yr)], width_ratios=[1, 0.025], hspace=0.35, wspace=0.03)
    norm = Normalize(0, a.clip_m)
    kw = dict(c=dd, cmap="viridis", norm=norm, s=0.08, lw=0, rasterized=True)
    for i, (j, lab, rng_) in enumerate(((2, "up [m]", zr), (1, "across [m]", yr))):
        ax = fig.add_subplot(gs[i, 0])
        sc = ax.scatter(X[win, 0], X[win, j], **{**kw, "c": dd[win]})
        ax.set_xlim(*xr); ax.set_ylim(*rng_); ax.set_aspect("equal")
        ax.set_ylabel(lab, fontsize=8); ax.tick_params(labelsize=7)
        ax.text(0.005, 0.97, "(a) side view" if i == 0 else "(b) top view", transform=ax.transAxes, fontsize=8, va="top")
        x0, y0 = xr[1] - 160, rng_[0] + 0.12 * np.ptp(rng_)
        ax.plot([x0, x0 + 100], [y0, y0], "k", lw=1.5)
        ax.text(x0 + 50, y0 + 0.04 * np.ptp(rng_), "100 m", ha="center", va="bottom", fontsize=7)
        if i == 1:
            ax.set_xlabel("along the bridge axis [m]", fontsize=8)
    cax = fig.add_subplot(gs[:, 1])
    cb = fig.colorbar(sc, cax=cax, extend="max")
    ticks = np.arange(0, a.clip_m + 0.1, 1)
    cb.set_ticks(ticks, labels=[f"{t:g}" for t in ticks[:-1]] + [f"\u2265{ticks[-1]:g}"])
    cb.set_label("distance to the nearest COLMAP dense point [m]", fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.savefig(a.out / "bridge_distance_levels.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(a.out / "bridge_distance_levels.png", bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    main()
