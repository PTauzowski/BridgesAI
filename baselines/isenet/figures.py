#!/usr/bin/env python
"""Paper figures for the ISENet baseline, from test.py outputs only (nothing is re-run).

    python figures.py --out <dir> \
        --diag <out>/scan24/diagnostics_00000023.npz \
        --run CasMVSNet=<casmvsnet_out>/summary.json --run ISENet=<isenet_out>/summary.json \
        --cloud <isenet_out>/isenet_024.ply --scan 24 --test-root <dtu_test> --stl-dir <Points/stl>

Figures (PDF + PNG at 300 dpi), each written only when its inputs are given:

- isenet_inputs:     image, sparse prior S, Canny edges E, edge mask ME of stage 2
- isenet_cascade:    depth of stages 1-3 on one colour scale, plus stage-3 confidence
- isenet_bimodal:    P(d) over the bimodal hypotheses at three edge pixels of stage 2
- isenet_ablation:   Accuracy / Completeness / Overall per run, next to the paper's Table 3
- isenet_per_scan:   Overall per DTU test scan for every run
- isenet_error_cloud: fused points seen from a test camera, coloured by distance to the scan (mm)
- isenet_bridge_cloud: fused bridge cloud in its own colours, from behind a test camera
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from isenet.io import read_cam_file  # noqa: E402

# Table 3 of the paper (mm): Accuracy, Completeness, Overall.
PAPER_TABLE3 = {
    "CasMVSNet": (0.325, 0.385, 0.355),
    "SF": (0.2515, 0.3210, 0.2863),
    "SF+SH": (0.2481, 0.3090, 0.2785),
    "SF+EH": (0.2393, 0.3204, 0.2798),
    "ISENet": (0.2379, 0.3154, 0.2767),
    "ISENet+EF": (0.2418, 0.3237, 0.2828),
}
OURS_COLOUR, PAPER_COLOUR = "#0072B2", "#999999"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    return name


def _depth_range(depth, mask=None):
    values = depth[mask] if mask is not None else depth[np.isfinite(depth)]
    return np.percentile(values, 2), np.percentile(values, 98)


def fig_inputs(diag, out):
    plt = _plt()
    image = diag["image"]
    panels = [("Reference image", image, {})]
    if "sparse" in diag:
        s = diag["sparse"]
        lo, hi = _depth_range(s)
        grey = np.repeat(image.mean(axis=2, keepdims=True), 3, axis=2) * 0.6
        rgba = plt.get_cmap("turbo")((np.clip(s, lo, hi) - lo) / max(hi - lo, 1e-6))[..., :3]
        valid = np.isfinite(s)
        # dilate for visibility: S is under 1% dense at full resolution
        from scipy.ndimage import grey_dilation, maximum_filter
        shown = maximum_filter(valid, size=5)
        colour = np.stack([grey_dilation(np.where(valid, rgba[..., c], 0), size=5) for c in range(3)], axis=-1)
        panels.append((f"Depth prior S ({valid.mean() * 100:.0f}% of pixels)",
                       np.where(shown[..., None], colour, grey), {}))
    if "canny" in diag:
        panels.append(("Canny edges E", diag["canny"], {"cmap": "gray_r"}))
    if "stage2_edge_mask" in diag:
        m = diag["stage2_edge_mask"]
        h, w = m.shape
        small = image[::image.shape[0] // h, ::image.shape[1] // w][:h, :w] * 0.5
        small[m] = (0.84, 0.37, 0.0)
        panels.append((f"Edge mask ME ({m.mean() * 100:.0f}%)", small, {}))
    fig, axes = plt.subplots(1, len(panels), figsize=(1.75 * len(panels), 1.5))
    for ax, (title, img, kw) in zip(np.atleast_1d(axes), panels):
        ax.imshow(img, **kw)
        ax.set_title(title, fontsize=6.5)
        ax.axis("off")
    return _save(fig, out, "isenet_inputs")


def fig_cascade(diag, out, unit="mm"):
    plt = _plt()
    lo, hi = _depth_range(diag["stage3_depth"])
    # explicit colourbar columns keep the four images the same size and the labels clear of each other
    fig, axes = plt.subplots(1, 7, figsize=(7.0, 1.45),
                             gridspec_kw={"width_ratios": [1, 1, 1, 0.05, 0.32, 1, 0.05], "wspace": 0.06})
    for ax, (key, title) in zip(axes[:3], [("stage1", "Stage 1 (1/4, 48 hyp.)"), ("stage2", "Stage 2 (1/2, 32 hyp.)"),
                                           ("stage3", "Stage 3 (1/1, 8 hyp.)")]):
        im = ax.imshow(diag[f"{key}_depth"], cmap="turbo", vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=6.5)
        ax.axis("off")
    cb = fig.colorbar(im, cax=axes[3])
    cb.set_label(f"depth ({unit})", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    axes[4].axis("off")
    im = axes[5].imshow(diag["stage3_confidence"], cmap="magma", vmin=0, vmax=1)
    axes[5].set_title("Stage-3 confidence", fontsize=6.5)
    axes[5].axis("off")
    cb = fig.colorbar(im, cax=axes[6])
    cb.ax.tick_params(labelsize=5.5)
    return _save(fig, out, "isenet_cascade")


def fig_bimodal(diag, out, n=3, unit="mm"):
    if "stage2_edge_values" not in diag:
        return None
    plt = _plt()
    values, prob = diag["stage2_edge_values"], diag["stage2_edge_prob"]
    half = values.shape[1] // 2
    gap = values[:, half] - values[:, half - 1]
    # the pixels whose two hypothesis clusters are furthest apart and both carry probability
    both = np.minimum(prob[:, :half].sum(1), prob[:, half:].sum(1))
    order = np.argsort(-(gap * (both > 0.05)))[:n]
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n, 1.5), sharey=True)
    for ax, i in zip(np.atleast_1d(axes), order):
        ax.vlines(values[i], 0, prob[i], color=OURS_COLOUR, lw=1.2)
        ax.plot(values[i], prob[i], "o", ms=2, color=OURS_COLOUR, label="P(d)")
        expected = float((values[i] * prob[i]).sum())
        ax.axvline(expected, color="#D55E00", lw=0.8, ls="--", label="regressed depth")
        v, u = diag["stage2_edge_pixels"][i]
        ax.set_title(f"edge pixel ({u}, {v}), stage 2", fontsize=6.5)
        ax.set_xlabel(f"depth hypothesis ({unit})")
    np.atleast_1d(axes)[0].set_ylabel("P(d)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=5.5, loc="upper right")
    return _save(fig, out, "isenet_bimodal")


def _mean_metrics(summary):
    rows = [s["eval"] for s in summary["scans"].values() if "eval" in s]
    return tuple(float(np.mean([r[k] for r in rows])) for k in ("mean_d2s", "mean_s2d", "overall")), len(rows)


def fig_ablation(runs, out):
    plt = _plt()
    names = list(runs)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.8), gridspec_kw={"wspace": 0.35})
    x = np.arange(len(names))
    for m, (ax, label) in enumerate(zip(axes, ["Accuracy (mm)", "Completeness (mm)", "Overall (mm)"])):
        ours = [_mean_metrics(runs[n])[0][m] for n in names]
        paper = [PAPER_TABLE3.get(n, (np.nan,) * 3)[m] for n in names]
        ax.bar(x - 0.18, ours, 0.36, color=OURS_COLOUR, label="this reimplementation")
        ax.bar(x + 0.18, paper, 0.36, color=PAPER_COLOUR, label="paper, Table 3")
        ax.set_xticks(x, names, rotation=30, ha="right", fontsize=6)
        ax.set_ylabel(label)
        ax.set_ylim(0, None)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=5.5)
    return _save(fig, out, "isenet_ablation")


def fig_per_scan(runs, out):
    plt = _plt()
    scans = sorted({s for r in runs.values() for s, e in r["scans"].items() if "eval" in e},
                   key=lambda s: int(s.replace("scan", "")))
    fig, ax = plt.subplots(figsize=(7.0, 1.8))
    width = 0.8 / len(runs)
    for i, (name, summary) in enumerate(runs.items()):
        vals = [summary["scans"].get(s, {}).get("eval", {}).get("overall", np.nan) for s in scans]
        ax.bar(np.arange(len(scans)) + (i - (len(runs) - 1) / 2) * width, vals, width,
               label=f"{name} (mean {np.nanmean(vals):.3f})")
    ax.set_xticks(np.arange(len(scans)), [s.replace("scan", "") for s in scans], fontsize=6)
    ax.set_xlabel("DTU scan")
    ax.set_ylabel("Overall (mm)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=5.5, ncol=len(runs))
    return _save(fig, out, "isenet_per_scan")


def fig_error_cloud(ply, scan, test_root, stl_dir, view, out, max_mm=2.0, max_points=4_000_000, seed=0):
    from plyfile import PlyData
    from scipy.spatial import cKDTree
    plt = _plt()
    v = PlyData.read(str(ply))["vertex"]
    pts = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    rng = np.random.default_rng(seed)
    if len(pts) > max_points:
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    s = PlyData.read(str(Path(stl_dir) / f"stl{scan:03d}_total.ply"))["vertex"]
    stl = np.stack([s["x"], s["y"], s["z"]], 1).astype(np.float64)
    dist = cKDTree(stl).query(pts, k=1, workers=-1)[0]

    K, E, _, _ = read_cam_file(Path(test_root) / f"scan{scan}" / f"cams/{view:08d}_cam.txt")
    h, w = 1200, 1600
    cam = pts @ E[:3, :3].T + E[:3, 3]
    uv = cam @ K.T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    vv = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    ok = (cam[:, 2] > 0) & (u >= 0) & (u < w) & (vv >= 0) & (vv < h)
    order = np.argsort(-cam[ok, 2])  # far first, so near points overwrite them
    img = np.full((h, w, 3), 1.0)
    colours = plt.get_cmap("viridis")(np.clip(dist[ok] / max_mm, 0, 1))[:, :3]
    img[vv[ok][order], u[ok][order]] = colours[order]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.imshow(img)
    ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, max_mm))
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label("distance to reference scan (mm)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    ax.set_title(f"scan {scan}: median {np.median(dist):.2f} mm", fontsize=6.5)
    return _save(fig, out, "isenet_error_cloud")


def fig_bridge_cloud(ply, cam_file, out, height=989, width=1320, back=0.6):
    """Fused bridge cloud in its own colours, from a test camera moved back along its axis by ``back`` x median depth."""
    from plyfile import PlyData
    plt = _plt()
    v = PlyData.read(str(ply))["vertex"]
    pts = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    rgb = np.stack([v["red"], v["green"], v["blue"]], 1) / 255.0
    K, E, _, _ = read_cam_file(cam_file)
    cam = pts @ E[:3, :3].T.astype(np.float64) + E[:3, 3]
    cam[:, 2] += back * np.median(cam[:, 2])
    uv = cam @ K.T.astype(np.float64)
    ok = cam[:, 2] > 1e-6
    u = np.round(uv[ok, 0] / uv[ok, 2]).astype(int)
    w = np.round(uv[ok, 1] / uv[ok, 2]).astype(int)
    inside = (u >= 0) & (u < width) & (w >= 0) & (w < height)
    order = np.argsort(-cam[ok, 2][inside])
    img = np.ones((height, width, 3))
    img[w[inside][order], u[inside][order]] = rgb[ok][inside][order]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(f"Bridge, fused ISENet cloud ({len(pts) / 1e6:.1f} M points)", fontsize=6.5)
    return _save(fig, out, "isenet_bridge_cloud")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diag", type=Path)
    parser.add_argument("--run", action="append", default=[], help="NAME=summary.json (NAME as in Table 3)")
    parser.add_argument("--cloud", type=Path)
    parser.add_argument("--scan", type=int, default=24)
    parser.add_argument("--view", type=int, default=23)
    parser.add_argument("--test-root", type=Path)
    parser.add_argument("--stl-dir", type=Path)
    parser.add_argument("--depth-unit", default="mm", help="label of depth axes; the bridge has no metric scale")
    parser.add_argument("--bridge-cloud", type=Path)
    parser.add_argument("--bridge-cam", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    made = []
    if args.diag:
        diag = dict(np.load(args.diag))
        made += [fig_inputs(diag, args.out), fig_cascade(diag, args.out, args.depth_unit),
                 fig_bimodal(diag, args.out, unit=args.depth_unit)]
    if args.run:
        runs = {k: json.loads(Path(v).read_text()) for k, v in (r.split("=", 1) for r in args.run)}
        made += [fig_ablation(runs, args.out), fig_per_scan(runs, args.out)]
    if args.cloud:
        made.append(fig_error_cloud(args.cloud, args.scan, args.test_root, args.stl_dir, args.view, args.out))
    if args.bridge_cloud:
        made.append(fig_bridge_cloud(args.bridge_cloud, args.bridge_cam, args.out))
    print("written:", ", ".join(m for m in made if m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
