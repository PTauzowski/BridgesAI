#!/usr/bin/env python
"""Figure 8: the labelled Gaussians of the joint model in 3D (seed 29). CPU only.

    python scripts/figure_labelled_gaussians.py --out <file without suffix>

Points are the centres of the Gaussians with opacity > 0.5, coloured by their most probable class; Gaussians whose most
probable class is background are hidden. The frame is the normalised scene frame rotated for display only: "up" is the
mean up vector of all cameras, the horizontal axis along the bridge is the principal direction of the deck centres. The
overview is cut to the box around the deck (its 1st to 99th percentiles along each axis, widened by 15 %); the numbers
of structural Gaussians outside the box are written to the JSON file. The close-up is a box around the top of the
highest tower (its size is --close-up times the deck length).
"""

from __future__ import annotations

import argparse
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
from matplotlib.lines import Line2D  # noqa: E402

from paths import checkpoint  # noqa: E402

CKPT = checkpoint("joint_s29")


def find_logits(sem: dict, n: int) -> torch.Tensor:
    for k, v in sem.items():
        if torch.is_tensor(v) and v.ndim == 2 and v.shape[0] == n and v.shape[1] == 5:
            return v
        if isinstance(v, dict):
            try:
                return find_logits(v, n)
            except KeyError:
                pass
    raise KeyError("no [N,5] logits in semantic_state")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--close-up", type=float, default=0.07)
    a = ap.parse_args()

    from icshm.data.dataset import load_dataset
    from icshm.geometry.cameras import apply_scene_transform, normalize_scene
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    cfg = resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig))
    ds = load_dataset(cfg)
    tr = normalize_scene(ds.cameras.cameras)
    cams = [apply_scene_transform(c, tr) for c in ds.cameras.cameras.values()]
    up = np.mean([-c.world_to_camera.double().numpy()[1, :3] for c in cams], 0)  # camera -y in world
    up /= np.linalg.norm(up)

    s = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = s["model_state"]
    means = m["means"].double().numpy()
    opac = torch.sigmoid(m["opacities"].double().flatten()).numpy()
    cls = find_logits(s["semantic_state"], means.shape[0]).argmax(1).numpy()
    keep = (opac > 0.5) & (cls > 0)
    deck = means[(opac > 0.5) & (cls == 1)]
    dc = deck - deck.mean(0)
    dc_h = dc - np.outer(dc @ up, up)
    along = np.linalg.svd(dc_h, full_matrices=False)[2][0]
    along -= along @ up * up; along /= np.linalg.norm(along)
    side = np.cross(up, along)
    R = np.stack([along, side, up])  # display frame rows
    X = (means - deck.mean(0)) @ R.T
    D = (deck - deck.mean(0)) @ R.T
    lo, hi = np.percentile(D, 1, 0), np.percentile(D, 99, 0)
    span = hi - lo
    lo, hi = lo - 0.15 * span[0], hi + 0.15 * span[0]
    lo[2] = np.percentile(D[:, 2], 1) - 0.05 * span[0]
    tower = X[keep & (cls == 3)]
    hi[2] = np.percentile(tower[:, 2], 99.5) + 0.05 * span[0] if len(tower) else hi[2]
    box = keep & np.all((X >= lo) & (X <= hi), 1)

    fig = plt.figure(figsize=(st.PAGE_W, 2.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1], wspace=0.0, left=0.0, right=1.0, top=0.95, bottom=0.04)
    order = (1, 4, 3, 2)  # cable drawn last
    ax = fig.add_subplot(gs[0], projection="3d", proj_type="ortho")
    for k in order:
        p = X[box & (cls == k)]
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.08 if k != 2 else 0.12, c=[st.CLASS_COL[k]], alpha=0.6, linewidths=0, depthshade=False, rasterized=True)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=1.1); ax.view_init(elev=28, azim=-62); ax.set_axis_off()
    ax.set_title("joint model: Gaussian centres (opacity > 0.5) by most probable class", pad=-14)

    # close-up around the highest tower top
    t_top = tower[np.argmax(tower[:, 2])]
    r = a.close_up * span[0]
    cl = keep & np.all(np.abs(X - t_top + [0, 0, r * 0.6]) <= [r, r, r * 0.8], 1)
    ax2 = fig.add_subplot(gs[1], projection="3d", proj_type="ortho")
    for k in order:
        p = X[cl & (cls == k)]
        ax2.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.6 if k != 2 else 0.9, c=[st.CLASS_COL[k]], alpha=0.75, linewidths=0, depthshade=False, rasterized=True)
    c0 = t_top - [0, 0, r * 0.6]
    ax2.set_xlim(c0[0] - r, c0[0] + r); ax2.set_ylim(c0[1] - r, c0[1] + r); ax2.set_zlim(c0[2] - 0.8 * r, c0[2] + 0.8 * r)
    ax2.set_box_aspect((1, 1, 0.8), zoom=1.25); ax2.view_init(elev=12, azim=-62); ax2.set_axis_off()
    ax2.set_title("close-up: top of a tower with the cables", pad=-14)
    handles = [Line2D([], [], marker="o", ls="", ms=4, color=st.CLASS_COL[k], label=st.CLASS_NAME[k]) for k in (1, 2, 3, 4)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    st.save(fig, a.out)
    n = {st.CLASS_NAME[k]: int((keep & (cls == k)).sum()) for k in (1, 2, 3, 4)}
    nin = {st.CLASS_NAME[k]: int((box & (cls == k)).sum()) for k in (1, 2, 3, 4)}
    rec = {"checkpoint": str(CKPT), "gaussians": int(len(means)), "opacity_gt_0.5_structural_argmax": n,
           "drawn_in_overview_box": nin, "outside_overview_box": {k: n[k] - nin[k] for k in n},
           "close_up_points": int(cl.sum()), "box_lo": lo.tolist(), "box_hi": hi.tolist()}
    Path(str(a.out) + ".json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
