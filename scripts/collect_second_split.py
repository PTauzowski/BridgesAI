#!/usr/bin/env python
"""Second split (Section 4.8): collect every evaluation into one table and one file per view. CPU only.

    python scripts/collect_second_split.py --root $WORK/second_split/runs --output-dir <dir>

results.tsv: method, seed, render (near plane, ray bound or input images), view set, number of views, pooled PSNR, mean
PSNR, SSIM, LPIPS (AlexNet), lowest PSNR of a view, views below 12 / 15 / 18 dB, structural mIoU, cable IoU.
per_view/<method>_<render>_s<seed>_<set>.csv: frame_id, psnr, ssim, lpips, valid_px, mse and, for our joint models, the
5x5 confusion matrix of the view, so that the bootstrap can pool squared errors and confusion matrices inside each
resample. The confusion matrices of the baselines are rebuilt by scripts/per_view_confusion.py.
Our models are read from evaluate_images.py and evaluate_labels.py, the baselines from evaluate_package.py.
"""
import argparse
import csv
import json
import re
from pathlib import Path

SETS = (("interpolation", "val_interpolation"), ("extrapolation", "val_extrapolation"))
COLS = ["method", "seed", "render", "view_set", "n_views", "pooled_psnr", "mean_psnr", "ssim", "lpips_alex",
        "min_view_psnr", "views_below_12dB", "views_below_15dB", "views_below_18dB", "structural_miou", "cable_iou", "source"]


def rgb_row(pv, pooled, ssim, lpips):
    p = [float(r["psnr"]) for r in pv]
    return {"n_views": len(p), "pooled_psnr": f"{pooled:.4f}", "mean_psnr": f"{sum(p) / len(p):.4f}", "ssim": f"{ssim:.4f}",
            "lpips_alex": f"{lpips:.4f}", "min_view_psnr": f"{min(p):.3f}", "views_below_12dB": sum(x < 12 for x in p),
            "views_below_15dB": sum(x < 15 for x in p), "views_below_18dB": sum(x < 18 for x in p)}


def write_pv(out, name, pv, conf=None):
    """frame_id, psnr, ssim, lpips (LPIPS-Alex), valid_px, mse (per pixel and channel, as the evaluator), and the
    5x5 confusion matrix (row = ground truth, ';'-joined) where the label output is stored per view."""
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "psnr", "ssim", "lpips", "valid_px", "mse", "confusion_5x5"])
        for r in pv:
            fid = str(r["frame_id"])
            w.writerow([r["frame_id"], r["psnr"], r["ssim"], r.get("lpips_alex", r.get("lpips")),
                        r.get("valid_pixel_count", r.get("valid_pixels", "")), r.get("mse", ""),
                        (conf or {}).get(fid, "")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    pvdir = a.output_dir / "per_view"
    pvdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for mdir in sorted((a.root / "ours").glob("*_s*")):
        m = re.fullmatch(r"(plain|rgb|joint)_s(\d+)", mdir.name)
        if not m:
            continue
        for rgb in sorted((mdir / "eval").glob("rgb_near*")):
            if not rgb.is_dir() or "partial" in rgb.name or not (rgb / "metrics.json").exists():
                continue
            near = rgb.name.split("near")[1]
            met = json.loads((rgb / "metrics.json").read_text())
            sem = mdir / "eval" / f"sem_near{near}" / "semantic_metrics.json"
            smet = json.loads(sem.read_text())["subsets"] if sem.exists() else None
            for label, key in SETS:
                pv = list(csv.DictReader(open(rgb / f"per_view_{key}.csv")))
                s = met[key]
                r = {"method": m.group(1), "seed": m.group(2), "render": f"near {near}", "view_set": label, "source": str(rgb.relative_to(a.root)),
                     **rgb_row(pv, s["pooled_mse_psnr"], s["mean_ssim"], s["mean_lpips_alex"])}
                if smet:
                    r.update(structural_miou=f"{smet[key]['model']['structural_miou']:.4f}",
                             cable_iou=f"{smet[key]['model']['per_class_iou']['2']:.4f}")
                rows.append(r)
                conf = {}
                sv = mdir / "eval" / f"sem_near{near}" / f"per_view_{key}.csv"
                if sv.exists():
                    conf = {str(x["frame_id"]): x["confusion_flat"] for x in csv.DictReader(open(sv))}
                write_pv(pvdir, f"{m.group(1)}_near{near}_s{m.group(2)}_{label}", pv, conf)
    for ev in sorted((a.root / "baselines").glob("**/evaluation.json")):
        if "partial" in str(ev) or "/package/" in str(ev):
            continue
        rel = ev.relative_to(a.root / "baselines").parts   # method, s<seed>[, bound or input]
        method, seed = rel[0], rel[1][1:]
        render = rel[2].replace("_", "-") if len(rel) > 3 else "native"
        d = json.loads(ev.read_text())["measured"]
        for label, key in SETS:
            s = d[key]
            r = {"method": method, "seed": seed, "render": render, "view_set": label, "source": str(ev.relative_to(a.root))}
            if s.get("per_view") and s["per_view"][0].get("psnr") is not None:
                r.update(rgb_row(s["per_view"], s["pooled_mse_psnr"], s["mean_ssim"], s["mean_lpips_alex"]))
                write_pv(pvdir, f"{method}_{render.replace(' ', '')}_s{seed}_{label}", s["per_view"])
            if s.get("structural_miou") is not None:
                r.update(structural_miou=f"{s['structural_miou']:.4f}", cable_iou=f"{s['per_class_iou']['2']:.4f}")
            rows.append(r)
    with open(a.output_dir / "results.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS, delimiter="\t", restval="")
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {a.output_dir / 'results.tsv'}")


if __name__ == "__main__":
    main()
