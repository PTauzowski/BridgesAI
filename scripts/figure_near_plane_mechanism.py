#!/usr/bin/env python
"""Figure 7: how the near plane removes the failed views of plain Gaussian splatting (seed 29). CPU only.

    python scripts/figure_near_plane_mechanism.py --out <file without suffix>

Left: three held-out extrapolation views on which plain splatting fails at the near plane of 0.01: the photograph, the
render at 0.01 and the same checkpoint rendered at 0.2, with the PSNR of each (from runners/05_evaluate_near_planes.sh).
Right: the camera of the first view in its own frame. Top: the bridge (a random subsample of the Gaussian centres with
opacity > 0.5) and the viewing frustum; bottom: the first 0.25 units in front of the camera, with every Gaussian whose
centre lies at a depth of at most 0.05 inside the image drawn as its 1-sigma ellipsoid coloured by opacity, and the
near plane z = 0.2 as a translucent quad.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import figure_style as st  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import cm, colors  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from PIL import Image  # noqa: E402

from paths import checkpoint, evaluation  # noqa: E402

CKPT = checkpoint("plain_s29")
VIEWS = (80, 48, 91)


def per_view(near):
    p = evaluation("plain_s29", "rgb", near) / "per_view_val_extrapolation.csv"
    return {int(r["frame_id"]): float(r["psnr"]) for r in csv.DictReader(open(p))}


def img(near, fid, name):
    return np.asarray(Image.open(evaluation("plain_s29", "rgb", near) / f"val_extrapolation/renders/{fid}/{name}.png").convert("RGB"))


def quat_to_R(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def P(v):  # camera frame (x right, y down, z forward) -> plot frame (x, forward, up)
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--depth", type=float, default=0.05)
    a = ap.parse_args()

    from icshm.data.dataset import load_dataset
    from icshm.geometry.cameras import apply_scene_transform, normalize_scene
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig))
    ds = load_dataset(cfg)
    tr = normalize_scene(ds.cameras.cameras)
    cam = apply_scene_transform(ds.cameras.cameras[VIEWS[0]], tr)

    state = torch.load(CKPT, map_location="cpu", weights_only=False)["model_state"]
    means = state["means"].double().numpy()
    opac = torch.sigmoid(state["opacities"].double().flatten()).numpy()
    scales = torch.exp(state["scales"].double()).numpy()
    quats = state["quats"].double().numpy()
    w2c = cam.world_to_camera.double().numpy()
    K = cam.K.double().numpy()
    W, H = cam.width, cam.height
    xc = means @ w2c[:3, :3].T + w2c[:3, 3]
    z = xc[:, 2]
    u = K[0, 0] * xc[:, 0] / np.maximum(z, 1e-12) + K[0, 2]
    v = K[1, 1] * xc[:, 1] / np.maximum(z, 1e-12) + K[1, 2]
    inside = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    near = np.where(inside & (z <= a.depth))[0]
    bridge = np.where(inside & (z > a.depth) & (opac > 0.5))[0]
    rng = np.random.default_rng(0)
    bridge_s = rng.choice(bridge, size=min(40000, len(bridge)), replace=False)
    zb = np.quantile(z[bridge], 0.5)

    def corners(d):
        c = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
        x = (c[:, 0] - K[0, 2]) / K[0, 0] * d
        y = (c[:, 1] - K[1, 2]) / K[1, 1] * d
        return np.stack([x, y, np.full(4, d)], -1)

    p01, p02 = per_view(0.01), per_view(0.2)
    fig = plt.figure(figsize=(st.PAGE_W, 3.65))
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, 1.55], wspace=0.04, hspace=0.06, left=0.02, right=0.99, top=0.93, bottom=0.02)
    for r, fid in enumerate(VIEWS):
        for c, (pic, lab, corner) in enumerate((
                (img(0.01, fid, "reference"), "photo (held out)", f"{fid:03d}, extrapolation"),
                (img(0.01, fid, "prediction"), "plain 3DGS, near 0.01", f"{p01[fid]:.1f} dB"),
                (img(0.2, fid, "prediction"), "same model, near 0.2", f"{p02[fid]:.1f} dB"))):
            ax = fig.add_subplot(gs[r, c])
            st.image_axis(ax, pic, lab if r == 0 else None, corner)

    # 3D panels: camera frame of VIEWS[0]
    norm = colors.Normalize(0, 1)
    cmap = plt.get_cmap("plasma")
    sub = gs[:, 3].subgridspec(2, 1, hspace=0.02)
    ax1 = fig.add_subplot(sub[0], projection="3d")
    pb = P(xc[bridge_s])
    ax1.scatter(pb[:, 0], pb[:, 1], pb[:, 2], s=0.05, c=[(0.35, 0.35, 0.4)], alpha=0.25, linewidths=0, depthshade=False)
    far = corners(zb * 1.15)
    for k in range(4):
        ax1.plot(*np.stack([np.zeros(3), P(far[k])]).T, color="k", lw=0.5)
    ax1.plot(*P(np.vstack([far, far[:1]])).T, color="k", lw=0.5)
    ax1.scatter(*P(xc[near]).T, s=4, c=cmap(norm(opac[near])), depthshade=False)
    ax1.set_title(f"view {VIEWS[0]:03d}: camera, frustum and bridge", pad=-2)
    fl = P(np.vstack([np.zeros((1, 3)), far]))
    ax1.set_xlim(fl[:, 0].min(), fl[:, 0].max()); ax1.set_ylim(0, fl[:, 1].max()); ax1.set_zlim(fl[:, 2].min(), fl[:, 2].max())
    ax1.set_box_aspect(np.ptp(fl, 0))
    ax2 = fig.add_subplot(sub[1], projection="3d")
    dz = 0.25
    fr = corners(dz)
    for k in range(4):
        ax2.plot(*np.stack([np.zeros(3), P(fr[k])]).T, color="k", lw=0.5)
    ax2.plot(*P(np.vstack([fr, fr[:1]])).T, color="k", lw=0.5)
    q = P(corners(0.2))
    ax2.add_collection3d(Poly3DCollection([q], facecolor=(0.2, 0.5, 0.9, 0.18), edgecolor=(0.2, 0.5, 0.9, 0.9), lw=0.6))
    ax2.text(*P(corners(0.2)[0] * [1, 1.25, 1]), "near plane 0.2", color=(0.1, 0.35, 0.75), fontsize=6, ha="center")
    q5 = P(corners(a.depth))
    ax2.add_collection3d(Poly3DCollection([q5], facecolor=(0.5, 0.5, 0.5, 0.06), edgecolor=(0.4, 0.4, 0.4, 0.6), lw=0.4, linestyle="--"))
    Rw = quat_to_R(quats[near])
    Rc = w2c[:3, :3][None] @ Rw
    t = np.linspace(0, 2 * np.pi, 18); s_ = np.linspace(0, np.pi, 10)
    sph = np.stack([np.outer(np.cos(t), np.sin(s_)), np.outer(np.sin(t), np.sin(s_)), np.outer(np.ones_like(t), np.cos(s_))], -1)
    sizes = []
    for i, g in enumerate(near):
        e = sph * scales[g] @ Rc[i].T + xc[g]
        pe = P(e)
        ax2.plot_surface(pe[..., 0], pe[..., 1], pe[..., 2], color=cmap(norm(opac[g])), alpha=0.85, linewidth=0, shade=True)
        sizes.append(float(scales[g].max()))
    lim = corners(dz)
    ax2.set_xlim(lim[:, 0].min(), lim[:, 0].max()); ax2.set_ylim(0, dz); ax2.set_zlim(-lim[:, 1].max(), -lim[:, 1].min())
    ax2.set_title(f"first {dz} units: {len(near)} Gaussians at z \u2264 {a.depth}", pad=-2)
    ax2.set_box_aspect((np.ptp(lim[:, 0]), dz, np.ptp(lim[:, 1])))
    for ax in (ax1, ax2):
        ax.view_init(elev=24, azim=-68)
        ax.set_axis_off()
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
        ax.grid(False)
    
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax2, fraction=0.035, pad=0.0, shrink=0.6)
    cb.set_label("opacity", fontsize=6); cb.ax.tick_params(labelsize=5)
    st.save(fig, a.out)
    rec = {"views": list(VIEWS), "psnr_near0.01": {f: p01[f] for f in VIEWS}, "psnr_near0.2": {f: p02[f] for f in VIEWS},
           "camera_view": VIEWS[0], "gaussians_0_to_depth": int(len(near)), "depth": a.depth,
           "their_opacity": [round(float(x), 3) for x in opac[near]], "their_depth": [round(float(x), 4) for x in z[near]],
           "their_max_scale": [round(x, 4) for x in sizes], "bridge_median_depth": float(zb),
           "bridge_points_drawn": int(len(bridge_s)), "of_bridge_points": int(len(bridge)), "checkpoint": str(CKPT)}
    Path(str(a.out) + ".json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if not k.startswith("their")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
