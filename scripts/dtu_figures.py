#!/usr/bin/env python
r"""Figures of the DTU experiment (Figure 18). CPU only.

    # error maps of one scan from one input camera: image | accuracy | completeness
    python scripts/dtu_figures.py error-map --distances <dtu_distances.npz> --scan-dir <2DGS DTU data>/scan24 --view 0 \
        --output fig_dtu_scan24_errors.png
    # bars per scan: ours against the values printed in the 2DGS paper
    python scripts/dtu_figures.py bars --summary <summary.csv> --output fig_dtu_bars.pdf

The distances come from `scripts/dtu_evaluate.py --distances-output`. Errors are in mm and clipped at --vmax (4 mm).
Points are drawn with a z-buffer through the COLMAP camera of the view; pixels without a point are grey, and the
photograph is dimmed outside the object mask.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

LITERATURE = REPO / "configs" / "dtu" / "literature_2dgs_table1.json"


def read_summary(path: Path) -> dict:
    """scan -> overall (mm) from summary_seed*.csv; rows without a numeric scan (the mean) are skipped."""
    out = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                out[int(row["scan"])] = float(row["overall"])
            except (KeyError, ValueError):
                continue
    return out


def splat(points: np.ndarray, values: np.ndarray, K: np.ndarray, w2c: np.ndarray, width: int, height: int):
    """Nearest-point z-buffer splat. Returns (value image with NaN background, hit mask)."""
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    front = z > 1e-6
    u = np.round(K[0, 0] * cam[front, 0] / z[front] + K[0, 2]).astype(np.int64)
    v = np.round(K[1, 1] * cam[front, 1] / z[front] + K[1, 2]).astype(np.int64)
    vals, zf = values[front], z[front]
    ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, vals, zf = u[ok], v[ok], vals[ok], zf[ok]
    # Nearest point per pixel: sort by (pixel, depth) and keep the first entry of each pixel.
    pixel = v * width + u
    order = np.lexsort((zf, pixel))
    first = np.ones(len(order), dtype=bool)
    first[1:] = pixel[order][1:] != pixel[order][:-1]
    keep = order[first]
    image = np.full((height, width), np.nan, dtype=np.float32)
    image[v[keep], u[keep]] = vals[keep]
    return image, ~np.isnan(image)


def mm_to_colmap_frame(points_mm: np.ndarray, scale_mat: np.ndarray) -> np.ndarray:
    scale = float(scale_mat[0, 0])
    return (points_mm - scale_mat[:3, 3][None]) / scale


def cmd_bars(args) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lit = json.loads(LITERATURE.read_text())
    ours = read_summary(args.summary)
    scans = lit["scans"]
    series = {name: values for name, values in lit["methods"].items()}
    series[args.label] = [ours.get(s, np.nan) for s in scans]
    x = np.arange(len(scans) + 1)
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for i, (name, values) in enumerate(series.items()):
        vals = list(values) + [float(np.nanmean(values))]
        ax.bar(x + (i - (len(series) - 1) / 2) * width, vals, width, label=name)
    ax.set_xticks(x, [str(s) for s in scans] + ["mean"])
    ax.set_xlabel("DTU scan")
    ax.set_ylabel("Chamfer distance (mm)")
    ax.legend(frameon=False, ncols=len(series))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.output, dpi=300)
    missing = [s for s in scans if s not in ours]
    print(json.dumps({"output": str(args.output), "ours_mean": float(np.nanmean(series[args.label])),
                      "missing_scans": missing}, indent=2))
    return 0


def cmd_error_map(args) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from icshm.baselines.dtu_adapter import read_colmap_cameras

    dist = np.load(args.distances)
    cams = np.load(args.scan_dir / "cameras.npz")
    scale_mat = cams["scale_mat_0"].astype(np.float64)
    cameras = read_colmap_cameras(args.scan_dir / "sparse" / "0")
    fid = sorted(cameras)[args.view]
    cam = cameras[fid]
    K, w2c = cam.K_raw.numpy(), cam.world_to_camera_raw.numpy()
    rgba = Image.open(args.scan_dir / "images" / cam.image_name)
    rgb = np.asarray(rgba.convert("RGB"))
    alpha = np.asarray(rgba.split()[3]) > 127 if rgba.mode == "RGBA" else None

    acc, _ = splat(mm_to_colmap_frame(dist["data_points"].astype(np.float64), scale_mat),
                   dist["data_to_stl"], K, w2c, cam.width, cam.height)
    comp, _ = splat(mm_to_colmap_frame(dist["stl_points"].astype(np.float64), scale_mat),
                    dist["stl_to_data"], K, w2c, cam.width, cam.height)

    shown = rgb.copy()
    if alpha is not None:
        # Dim everything outside the object mask: only the masked object is scored.
        shown[~alpha] = (0.35 * shown[~alpha] + 0.65 * 255).astype(np.uint8)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    panels = [(shown, "input view (dimmed outside the object mask)"),
              (acc, "accuracy: reconstruction → GT"), (comp, "completeness: GT → reconstruction")]
    cmap = plt.get_cmap(args.cmap).copy()
    cmap.set_bad("0.82")  # grey: no points here, distinct from the near-white top of inferno
    im = None
    for ax, (data, title) in zip(axes, panels):
        if data.ndim == 3:
            ax.imshow(data)
        else:
            im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=0.0, vmax=args.vmax, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    cbar = fig.colorbar(im, ax=axes[1:], fraction=0.025, pad=0.01)
    cbar.set_label(f"distance (mm), clipped at {args.vmax:g}; grey = no points")
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    # Registration check: splatted reconstruction pixels should fall on the object mask (image alpha).
    on_mask = None if alpha is None else {
        "accuracy": float(alpha[np.isfinite(acc)].mean()), "completeness": float(alpha[np.isfinite(comp)].mean())}
    print(json.dumps({"output": str(args.output), "view": int(fid), "image": cam.image_name,
                      "image_size": [int(rgb.shape[1]), int(rgb.shape[0])], "camera_size": [cam.width, cam.height],
                      "accuracy_px": int(np.isfinite(acc).sum()), "completeness_px": int(np.isfinite(comp).sum()),
                      "fraction_on_object_mask": on_mask}, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    bars = sub.add_parser("bars")
    bars.add_argument("--summary", type=Path, required=True)
    bars.add_argument("--label", default="Ours (B_global)")
    bars.add_argument("--output", type=Path, required=True)
    emap = sub.add_parser("error-map")
    emap.add_argument("--distances", type=Path, required=True)
    emap.add_argument("--scan-dir", type=Path, required=True)
    emap.add_argument("--view", type=int, default=0, help="index into the sorted COLMAP image ids")
    emap.add_argument("--vmax", type=float, default=4.0)
    emap.add_argument("--cmap", default="inferno")
    emap.add_argument("--dpi", type=int, default=200)
    emap.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    return cmd_bars(args) if args.command == "bars" else cmd_error_map(args)


if __name__ == "__main__":
    sys.exit(main())
