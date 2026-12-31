#!/usr/bin/env python
"""Dimensions of the reconstructed bridge against published values, and distances to the COLMAP cloud (Sections 3.1 and
4.9). CPU only.

    python scripts/bridge_dimensions.py --out <dir>

Sources, all in the normalised scene frame:
  joint_s17/29/43  opaque (> 0.5) Gaussians of the joint model, class = most probable class;
  rgb_s17/29/43    opaque Gaussians of the RGB model; class of the nearest opaque Gaussian of the joint model of the
                   same seed within --label-radius, else unlabelled;
  colmap           the COLMAP dense cloud of the bridge (328 training images), class transferred from the joint model
                   of seed 29 in the same way.
Automatic procedure, the same for every source:
  1. frame: principal axes of the deck points (1-99 % trimmed per axis): bridge axis e1 = largest variance, up =
     smallest variance, oriented so that the tower points lie above the deck; width axis e2 = up x e1.
  2. towers: the tower points split into two groups by 1-D 2-means along e1; the axis of a tower is the median (e1, e2)
     position of its group. Main span = horizontal distance between the two axes.
  3. tower top = 99.5 % quantile of the height of the group; deck level = median height of the deck points within 0.03
     units of the tower along e1; base = 0.5 % quantile of the height of the group's tower and foundation points.
  4. deck width: the deck points of the middle 80 % of the main span in 20 slices along e1; per slice the 1-99 % spread
     along e2; the median over the slices.
Published (Nansha Bridge, Dasha waterway span): main span 1200 m, tower height 193 m, deck width 49.7 m.
Cloud to cloud: nearest-neighbour distances between the opaque Gaussian centres of a model and the COLMAP cloud, both
directions, median and 90th percentile, overall and per class, in metres at 830 m per unit, inside a box around the
labelled structure (the COLMAP cloud also holds water, banks and sky noise).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from paths import RUNS, checkpoint  # noqa: E402

CK = {m: checkpoint(m) for m in ("joint_s17", "joint_s29", "joint_s43", "rgb_s17", "rgb_s29", "rgb_s43")}
FUSED = RUNS / "mvs/colmap_bridge/dense/fused.ply"
CLASSES = {0: "background", 1: "deck", 2: "cable", 3: "tower", 4: "foundation"}
# Main span and tower height: Hou, Hou and Bao (2026), China Journal of Highway and Transport 39(1) 87-98; span and
# deck width: see the references of the paper.
PUB = {"span_m": 1200.0, "tower_m": 193.0, "deck_width_m": 49.7}
M_PER_UNIT = 830.0


def load_gaussians(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    st = ck["model_state"]
    means = st["means"].double().numpy()
    op = torch.sigmoid(st["opacities"].double().flatten()).numpy()
    cls = ck["semantic_state"]["logits"].argmax(1).numpy() if "semantic_state" in ck else None
    return means, op, cls


def transfer(points, ref_pts, ref_cls, radius):
    d, j = cKDTree(ref_pts).query(points, k=1, distance_upper_bound=radius)
    out = np.full(len(points), -1)
    ok = np.isfinite(d)
    out[ok] = ref_cls[j[ok]]
    return out


def trimmed(x, lo=1, hi=99):
    m = np.ones(len(x), bool)
    for k in range(x.shape[1]):
        a, b = np.percentile(x[:, k], [lo, hi])
        m &= (x[:, k] >= a) & (x[:, k] <= b)
    return x[m]


def measure(pts, cls):
    deck, tower, found = pts[cls == 1], pts[cls == 3], pts[cls == 4]
    if len(deck) < 100 or len(tower) < 100:
        return None
    d = trimmed(deck)
    c = d.mean(0)
    _, _, vt = np.linalg.svd(d - c, full_matrices=False)
    e1, up = vt[0], vt[2]
    if np.median((tower - c) @ up) < 0:
        up = -up
    e2 = np.cross(up, e1)
    P = lambda x: np.stack([(x - c) @ e1, (x - c) @ e2, (x - c) @ up], 1)
    D, T, F = P(deck), P(tower), P(found) if len(found) else np.zeros((0, 3))
    a = T[:, 0]
    c1, c2 = np.percentile(a, 25), np.percentile(a, 75)
    for _ in range(50):
        lab = np.abs(a - c1) > np.abs(a - c2)
        n1, n2 = a[~lab].mean(), a[lab].mean()
        if np.isclose(n1, c1) and np.isclose(n2, c2):
            break
        c1, c2 = n1, n2
    towers = []
    for g in (~lab, lab):
        G = T[g]
        ax = np.median(G[:, :2], 0)
        top = np.quantile(G[:, 2], 0.995)
        near = D[np.abs(D[:, 0] - ax[0]) < 0.03]
        deck_level = float(np.median(near[:, 2])) if len(near) else float(np.median(D[:, 2]))
        Fg = F[np.linalg.norm(F[:, :2] - ax, axis=1) < 0.06] if len(F) else F
        base = np.quantile(np.concatenate([G[:, 2], Fg[:, 2]]), 0.005)
        towers.append({"axis_e1": float(ax[0]), "axis_e2": float(ax[1]), "top": float(top), "deck_level": deck_level,
                       "base": float(base), "n_points": int(len(G)), "n_foundation_points": int(len(Fg))})
    towers.sort(key=lambda t: t["axis_e1"])
    span = float(np.hypot(towers[1]["axis_e1"] - towers[0]["axis_e1"], towers[1]["axis_e2"] - towers[0]["axis_e2"]))
    lo, hi = towers[0]["axis_e1"] + 0.1 * span, towers[1]["axis_e1"] - 0.1 * span
    mid = D[(D[:, 0] > lo) & (D[:, 0] < hi)]
    edges = np.linspace(lo, hi, 21)
    widths = [np.subtract(*np.percentile(mid[(mid[:, 0] >= edges[k]) & (mid[:, 0] < edges[k + 1]), 1], [99, 1]))
              for k in range(20) if ((mid[:, 0] >= edges[k]) & (mid[:, 0] < edges[k + 1])).sum() >= 20]
    width = float(np.median(widths)) if widths else float("nan")
    above = float(np.mean([t["top"] - t["deck_level"] for t in towers]))
    total = float(np.mean([t["top"] - t["base"] for t in towers]))
    return {"span_units": span, "tower_above_deck_units": above, "tower_total_units": total, "deck_width_units": width,
            "towers": towers, "deck_width_slices": [float(w) for w in widths], "n_deck": int(len(deck)),
            "n_tower": int(len(tower)), "n_foundation": int(len(found)),
            "frame": {"centre": c.tolist(), "e1": e1.tolist(), "e2": e2.tolist(), "up": up.tolist()},
            "_proj": (D, T, F)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label-radius", type=float, default=0.02)
    ap.add_argument("--opacity", type=float, default=0.5)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from near_plane_rule import read_ply_xyz
    from icshm.data.dataset import load_dataset
    from icshm.geometry.cameras import normalize_scene, transform_points
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig))
    ds = load_dataset(cfg)
    tr = normalize_scene(ds.cameras.cameras)
    src = {}
    joint = {}
    for s in (17, 29, 43):
        m, op, cl = load_gaussians(CK[f"joint_s{s}"])
        k = op > a.opacity
        joint[s] = (m[k], cl[k])
        src[f"joint_s{s}"] = (m[k], cl[k])
        print(f"joint_s{s}: {k.sum()} opaque of {len(m)}", flush=True)
    for s in (17, 29, 43):
        m, op, _ = load_gaussians(CK[f"rgb_s{s}"])
        k = op > a.opacity
        src[f"rgb_s{s}"] = (m[k], transfer(m[k], *joint[s], a.label_radius))
        print(f"rgb_s{s}: {k.sum()} opaque", flush=True)
    raw = read_ply_xyz(FUSED)
    col = transform_points(torch.from_numpy(raw), tr).numpy()
    src["colmap"] = (col, transfer(col, *joint[29], a.label_radius))
    print(f"colmap: {len(col)} points, labelled {(src['colmap'][1] >= 0).sum()}", flush=True)

    rows, full = [], {}
    for name, (p, c) in src.items():
        r = measure(p, c)
        if r is None:
            rows.append({"source": name, "note": "too few deck/tower points"}); continue
        full[name] = {k: v for k, v in r.items() if k != "_proj"}
        row = {"source": name, "n_points": len(p), "span_units": r["span_units"], "tower_above_deck_units": r["tower_above_deck_units"],
               "tower_total_units": r["tower_total_units"], "deck_width_units": r["deck_width_units"]}
        row.update(span_m_at_830=r["span_units"] * M_PER_UNIT, tower_total_m_at_830=r["tower_total_units"] * M_PER_UNIT,
                   tower_above_deck_m_at_830=r["tower_above_deck_units"] * M_PER_UNIT, deck_width_m_at_830=r["deck_width_units"] * M_PER_UNIT,
                   ratio_span_width=r["span_units"] / r["deck_width_units"], ratio_span_tower=r["span_units"] / r["tower_total_units"],
                   ratio_tower_width=r["tower_total_units"] / r["deck_width_units"],
                   m_per_unit_from_span=PUB["span_m"] / r["span_units"], m_per_unit_from_tower=PUB["tower_m"] / r["tower_total_units"],
                   m_per_unit_from_width=PUB["deck_width_m"] / r["deck_width_units"],
                   tower_total_minus_published_m=r["tower_total_units"] * M_PER_UNIT - PUB["tower_m"],
                   tower_above_deck_minus_published_m=r["tower_above_deck_units"] * M_PER_UNIT - PUB["tower_m"])
        rows.append(row)
    rows.append({"source": "published", "span_m_at_830": PUB["span_m"], "tower_total_m_at_830": PUB["tower_m"],
                 "deck_width_m_at_830": PUB["deck_width_m"], "ratio_span_width": PUB["span_m"] / PUB["deck_width_m"],
                 "ratio_span_tower": PUB["span_m"] / PUB["tower_m"], "ratio_tower_width": PUB["tower_m"] / PUB["deck_width_m"]})
    cols = ["source", "n_points", "span_units", "tower_above_deck_units", "tower_total_units", "deck_width_units",
            "span_m_at_830", "tower_above_deck_m_at_830", "tower_total_m_at_830", "deck_width_m_at_830", "ratio_span_width",
            "ratio_span_tower", "ratio_tower_width", "m_per_unit_from_span", "m_per_unit_from_tower", "m_per_unit_from_width", "tower_total_minus_published_m",
            "tower_above_deck_minus_published_m", "note"]
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else v
    with open(a.out / "dimensions.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", restval="")
        w.writeheader(); w.writerows([{k: fmt(v) for k, v in r.items()} for r in rows])

    # cloud-to-cloud, inside a box around the labelled structure of joint s29 (padded by 0.05 units)
    sp, sc = joint[29]
    struct = sp[(sc >= 1)]
    lo, hi = np.percentile(struct, 0.5, axis=0) - 0.05, np.percentile(struct, 99.5, axis=0) + 0.05
    inbox = lambda x: np.all((x >= lo) & (x <= hi), axis=1)
    cp, cc = src["colmap"]
    kc = inbox(cp)
    tree_c = cKDTree(cp[kc])
    c2c = []
    for name in ("joint_s17", "joint_s29", "joint_s43", "rgb_s17", "rgb_s29", "rgb_s43"):
        p, c = src[name]
        kp = inbox(p)
        P, C = p[kp], c[kp]
        d_gc, _ = tree_c.query(P, k=1)
        d_cg, _ = cKDTree(P).query(cp[kc], k=1)
        for cname, mg, mc in [("all", np.ones(len(P), bool), np.ones(kc.sum(), bool))] + \
                [(CLASSES[k], C == k, cc[kc] == k) for k in range(5)]:
            if mg.sum() < 10 or mc.sum() < 10:
                continue
            g, h = d_gc[mg] * M_PER_UNIT, d_cg[mc] * M_PER_UNIT
            c2c.append({"model": name, "class": cname, "n_gaussians": int(mg.sum()), "n_colmap": int(mc.sum()),
                        "gauss_to_colmap_median_m": f"{np.median(g):.2f}", "gauss_to_colmap_p90_m": f"{np.percentile(g, 90):.2f}",
                        "colmap_to_gauss_median_m": f"{np.median(h):.2f}", "colmap_to_gauss_p90_m": f"{np.percentile(h, 90):.2f}"})
    with open(a.out / "cloud_to_cloud.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, list(c2c[0]), delimiter="\t")
        w.writeheader(); w.writerows(c2c)
    (a.out / f"geometry.json").write_text(json.dumps({"measurements": full, "published": PUB, "label_radius": a.label_radius,
                                                      "opacity": a.opacity, "box": [lo.tolist(), hi.tolist()],
                                                      "checkpoints": {k: str(v) for k, v in CK.items()}, "colmap": str(FUSED)},
                                                     indent=1) + "\n")
    figure(a.out, src["joint_s29"], rows)
    print(open(a.out / "dimensions.tsv").read())
    print(open(a.out / "cloud_to_cloud.tsv").read())


def figure(out, joint29, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p, c = joint29
    r = measure(p, c)
    D, T, F = r["_proj"]
    VX = 3.0  # vertical exaggeration of the side view
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1])
    ax0, ax1 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    cols = {"deck": "#4e79a7", "tower": "#e15759", "foundation": "#9c755f"}
    rng = np.random.default_rng(0)
    t0, t1 = r["towers"][0]["axis_e1"], r["towers"][1]["axis_e1"]
    lo, hi = (t0 - 0.45 * (t1 - t0)) * M_PER_UNIT, (t1 + 0.45 * (t1 - t0)) * M_PER_UNIT
    for name, X in (("deck", D), ("foundation", F), ("tower", T)):
        if len(X):
            s = X[rng.choice(len(X), min(len(X), 60000), replace=False)]
            ax0.scatter(s[:, 0] * M_PER_UNIT, s[:, 2] * M_PER_UNIT * VX, s=0.15, c=cols[name], label=name, rasterized=True)
    for t in r["towers"]:
        x = t["axis_e1"] * M_PER_UNIT
        ax0.axvline(x, color="k", lw=0.6, ls="--")
        for lev, st in ((t["top"], "-"), (t["deck_level"], ":"), (t["base"], "-.")):
            ax0.plot([x - 70, x + 70], [lev * M_PER_UNIT * VX] * 2, "k", ls=st, lw=0.8)
    ax0.annotate("", xy=(t0 * M_PER_UNIT, -150 * VX), xytext=(t1 * M_PER_UNIT, -150 * VX),
                 arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax0.text((t0 + t1) / 2 * M_PER_UNIT, -140 * VX, f"main span {r['span_units'] * M_PER_UNIT:.0f} m (published 1200 m)",
             ha="center", va="bottom", fontsize=8)
    ax0.set_xlim(lo, hi); ax0.set_ylim(-175 * VX, 230 * VX)
    yt = np.arange(-150, 201, 50); ax0.set_yticks(yt * VX, [str(v) for v in yt])
    ax0.set_xlabel("along the bridge axis [m, 830 m per unit]", fontsize=8)
    ax0.set_ylabel(f"up [m] (x{VX:g} vertical)", fontsize=8)
    ax0.set_title(f"(a) joint model, seed 29, opaque labelled Gaussians. Tower {r['tower_total_units'] * M_PER_UNIT:.0f} m "
                  f"(published {PUB['tower_m']:g} m), {r['tower_above_deck_units'] * M_PER_UNIT:.0f} m above the deck;\n"
                  f"deck width {r['deck_width_units'] * M_PER_UNIT:.1f} m (published 49.7 m). Lines: tower top, deck level, base.",
                  fontsize=7.5)
    ax0.legend(markerscale=25, fontsize=7, loc="upper right", frameon=False)
    ax0.tick_params(labelsize=7)
    srcs = [x for x in rows if "m_per_unit_from_span" in x]
    colour = lambda n: "#4e79a7" if n.startswith("joint") else "#f28e2b" if n.startswith("rgb") else "#59a14f"
    for k, key in enumerate(("m_per_unit_from_span", "m_per_unit_from_tower", "m_per_unit_from_width")):
        for j, x in enumerate(srcs):
            ax1.scatter(k + (j - (len(srcs) - 1) / 2) * 0.07, x[key], s=14, c=colour(x["source"]),
                        label=x["source"].split("_")[0] if k == 0 and x["source"] in ("joint_s17", "rgb_s17", "colmap") else None)
    ax1.axhline(M_PER_UNIT, color="grey", lw=0.8, ls="--")
    ax1.text(-0.42, M_PER_UNIT + 2, "830 m per unit", fontsize=7, color="grey")
    ax1.set_xticks([0, 1, 2], ["main span (1200 m)", f"tower, total ({PUB['tower_m']:g} m)", "deck width (49.7 m)"], fontsize=8)
    ax1.set_ylabel("implied metres per scene unit", fontsize=8); ax1.tick_params(labelsize=7)
    ax1.set_title("(b) scale implied by each published dimension (seeds 17, 29, 43; COLMAP dense cloud)", fontsize=7.5)
    ax1.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / f"geometry_check.pdf"); fig.savefig(out / f"geometry_check.png", dpi=200)


if __name__ == "__main__":
    main()
