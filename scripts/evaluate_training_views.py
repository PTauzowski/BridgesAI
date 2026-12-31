#!/usr/bin/env python
"""The models scored on their own 328 training views, beside the 60 held-out views, with the same code (Section 4.3).

    python scripts/evaluate_training_views.py run --output-dir <dir> [--units joint_s29@0.2,...]
    python scripts/evaluate_training_views.py summary --output-dir <dir> [--per-view <dir of collect_per_view.py>]

Models: plain, RGB and joint model of the first split, seeds 17, 29, 43. Near planes 0.2 and 0.01.
Renderer: icshm.export.checkpoint_renderer.render_pinhole with only the near plane replaced (render_views.with_near),
undistorted pinhole space with the camera's own K. Metrics: icshm.evaluation.metrics.rgb_metrics (PSNR, Gaussian SSIM 11/1.5 on valid pixels,
LPIPS-Alex) and update_confusion / semantic_metrics on the undistortion-valid pixels.
Sets: train_labeled (228), train_unlabeled (100), val_interpolation (30), val_extrapolation (30). Images are scored on
every view; labels only on labelled views (all 228 train_labeled and all 60 held-out views are labelled).
Per unit (model, near) one per-view TSV: frame, set, valid_px, mse, psnr, ssim, lpips_alex and, for joint models with
labels, the 5x5 confusion (rows ground truth, columns prediction).
Summary per model, near and set group (train = 328 views, train_labeled, heldout = 60, val_interpolation,
val_extrapolation): pooled PSNR = 10 log10(1 / MSE pooled over all valid pixels of the group), mean per-view PSNR,
mean SSIM, mean LPIPS-Alex, and from the confusion summed over the group: structural mIoU (mean IoU of classes 1-4) and
the IoU of deck, cable, tower, foundation. With --per-view the held-out PSNR and
SSIM at 0.2 are compared with those of evaluate_images.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

SETS = ("train_labeled", "train_unlabeled", "val_interpolation", "val_extrapolation")
GROUPS = {"train": ("train_labeled", "train_unlabeled"), "train_labeled": ("train_labeled",),
          "heldout": ("val_interpolation", "val_extrapolation"), "val_interpolation": ("val_interpolation",),
          "val_extrapolation": ("val_extrapolation",)}
CLASSES = {1: "deck", 2: "cable", 3: "tower", 4: "foundation"}
ORDER = ([f"{m}_s29@0.2" for m in ("plain", "rgb", "joint")] + [f"{m}_s29@0.01" for m in ("plain", "rgb", "joint")]
         + [f"{m}_s{s}@{n}" for s in (17, 43) for n in ("0.2", "0.01") for m in ("plain", "rgb", "joint")])


def unit_path(out, unit):
    m, n = unit.split("@")
    return out / "per_view" / f"{m}_near{n}.tsv"


def cmd_run(a):
    import torch
    import render_views as rv
    from icshm.evaluation.metrics import rgb_metrics, update_confusion
    from icshm.export.checkpoint_renderer import render_pinhole
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    ds, split, tr = rv.setup("splits/stage1_primary.json")
    frames = [(s, int(f)) for s in SETS for f in getattr(split, s)]
    assert len([1 for s, _ in frames if s.startswith("train")]) == 328, "expected 328 training cameras"
    if a.limit:  # smoke test only: the first and last views of each set
        frames = [x for s in SETS for x in ([y for y in frames if y[0] == s][:a.limit])]
    (a.output_dir / "per_view").mkdir(parents=True, exist_ok=True)
    units = a.units.split(",") if a.units else ORDER
    for unit in units:
        p = unit_path(a.output_dir, unit)
        if p.exists():
            print(f"{unit}: exists, skipped", flush=True); continue
        mname, near = unit.split("@")
        t0 = time.time()
        loaded = rv.with_near(rv.load(mname, a.device), float(near))
        joint = loaded.semantic_logits is not None
        rows = []
        for k, (subset, fid) in enumerate(frames):
            s = ds.get(fid)
            with torch.inference_mode():
                rgb, cls = render_pinhole(loaded, ds.cameras.cameras[fid], tr)
            pred = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().clamp(0, 1).to(a.device)
            target, valid = s.rgb.to(a.device), s.valid.to(a.device)
            m = rgb_metrics(pred, target, valid, compute_vgg_lpips=False)
            mse = ((pred - target) ** 2)[valid.unsqueeze(0).expand_as(pred)].mean().item()
            r = {"frame": fid, "set": subset, "valid_px": int(valid.sum().item()), "mse": f"{mse:.8e}",
                 "psnr": f"{m.psnr:.5f}", "ssim": f"{m.ssim:.6f}", "lpips_alex": f"{m.lpips_alex:.6f}",
                 "labelled": int(s.semantic is not None), "confusion_5x5": ""}
            if joint and s.semantic is not None:
                conf = torch.zeros(5, 5, dtype=torch.int64)
                update_confusion(conf, torch.from_numpy(cls.astype(np.int64)), s.semantic, s.valid)
                r["confusion_5x5"] = ";".join(str(int(x)) for x in conf.flatten())
            rows.append(r)
            if k % 50 == 0:
                print(f"{unit}: {k}/{len(frames)} ({time.time() - t0:.0f} s)", flush=True)
        tmp = p.with_suffix(".tsv.partial")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
        tmp.rename(p)
        rec = {"unit": unit, "checkpoint": str(rv.ckpt(mname)), "near_plane": float(near), "views": len(rows),
               "seconds": round(time.time() - t0, 1), "renderer": "checkpoint_renderer.render_pinhole, near replaced",
               "metrics": "icshm.evaluation.metrics.rgb_metrics / update_confusion (frozen)"}
        (p.with_suffix(".json")).write_text(json.dumps(rec, indent=1) + "\n")
        del loaded
        torch.cuda.empty_cache()
        print(f"{unit}: done in {time.time() - t0:.0f} s", flush=True)


def iou_from(conf):
    out = {}
    for c, n in CLASSES.items():
        tp = conf[c, c]; den = conf[:, c].sum() + conf[c, :].sum() - tp
        out[n] = tp / den if den > 0 else float("nan")
    return out


def cmd_summary(a):
    rows = []
    for p in sorted((a.output_dir / "per_view").glob("*_near*.tsv")):
        mname, near = p.stem.rsplit("_near", 1)
        model, seed = mname.rsplit("_s", 1)
        pv = list(csv.DictReader(open(p), delimiter="\t"))
        for g, sets in GROUPS.items():
            rr = [r for r in pv if r["set"] in sets]
            px = sum(int(r["valid_px"]) for r in rr)
            mse = sum(float(r["mse"]) * int(r["valid_px"]) for r in rr) / px
            row = {"model": model, "seed": seed, "near": near, "views": g, "n_views": len(rr),
                   "pooled_psnr": f"{10 * math.log10(1 / mse):.3f}",
                   "mean_view_psnr": f"{np.mean([float(r['psnr']) for r in rr]):.3f}",
                   "mean_ssim": f"{np.mean([float(r['ssim']) for r in rr]):.4f}",
                   "mean_lpips_alex": f"{np.mean([float(r['lpips_alex']) for r in rr]):.4f}"}
            lab = [r for r in rr if r["confusion_5x5"]]
            row["n_label_views"] = len(lab)
            if lab:
                conf = sum(np.array([int(x) for x in r["confusion_5x5"].split(";")]).reshape(5, 5) for r in lab).astype(float)
                iou = iou_from(conf)
                row["structural_miou"] = f"{np.nanmean(list(iou.values())):.4f}"
                row.update({f"iou_{n}": f"{v:.4f}" for n, v in iou.items()})
            rows.append(row)
    # three-seed mean and range
    agg = []
    for key in sorted({(r["model"], r["near"], r["views"]) for r in rows}):
        rr = [r for r in rows if (r["model"], r["near"], r["views"]) == key]
        if len(rr) < 2:
            continue
        row = {"model": key[0], "seed": "mean(" + ",".join(r["seed"] for r in rr) + ")", "near": key[1], "views": key[2],
               "n_views": rr[0]["n_views"], "n_label_views": rr[0]["n_label_views"]}
        for k in rr[0]:
            if k not in row and k not in ("seed",) and rr[0][k] != "" and all(r.get(k, "") != "" for r in rr):
                v = [float(r[k]) for r in rr]
                row[k] = f"{np.mean(v):.4f} [{min(v):.4f}, {max(v):.4f}]"
        agg.append(row)
    cols = ["model", "seed", "near", "views", "n_views", "n_label_views", "pooled_psnr", "mean_view_psnr", "mean_ssim",
            "mean_lpips_alex", "structural_miou", "iou_deck", "iou_cable", "iou_tower", "iou_foundation"]
    with open(a.output_dir / "summary.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", restval="", extrasaction="ignore")
        w.writeheader(); w.writerows(rows + agg)
    # train - heldout gaps
    gaps = []
    for r in rows:
        if r["views"] != "train":
            continue
        h = [x for x in rows if (x["model"], x["seed"], x["near"], x["views"]) == (r["model"], r["seed"], r["near"], "heldout")]
        if not h:
            continue
        h = h[0]; g = {"model": r["model"], "seed": r["seed"], "near": r["near"]}
        for k in ("pooled_psnr", "mean_view_psnr", "mean_ssim", "structural_miou"):
            if r.get(k) and h.get(k):
                g[f"train_minus_heldout_{k}"] = f"{float(r[k]) - float(h[k]):.4f}"
        tl = [x for x in rows if (x["model"], x["seed"], x["near"], x["views"]) == (r["model"], r["seed"], r["near"], "train_labeled")]
        if tl and tl[0].get("structural_miou") and h.get("structural_miou"):
            g["train_labeled_minus_heldout_structural_miou"] = f"{float(tl[0]['structural_miou']) - float(h['structural_miou']):.4f}"
        gaps.append(g)
    if gaps:
        cols = list(dict.fromkeys(k for g in gaps for k in g))
        with open(a.output_dir / "gaps.tsv", "w", newline="") as f:
            w = csv.DictWriter(f, cols, delimiter="\t", restval=""); w.writeheader(); w.writerows(gaps)
    # self-check against the stored held-out per-view values at 0.2
    if a.per_view and a.per_view.exists():
        chk = []
        for p in sorted((a.output_dir / "per_view").glob("*_near0.2.tsv")):
            mname = p.stem.rsplit("_near", 1)[0]; model, seed = mname.rsplit("_s", 1)
            ours = {int(r["frame"]): r for r in csv.DictReader(open(p), delimiter="\t")}
            for subset in ("val_interpolation", "val_extrapolation"):
                ref = a.per_view / f"{model}_near0.2_s{seed}_{subset.split('_')[1]}.csv"
                if not ref.exists():
                    continue
                d_psnr, d_ssim = [], []
                for r in csv.DictReader(open(ref)):
                    f = int(r["frame_id"])
                    if f in ours:
                        d_psnr.append(abs(float(ours[f]["psnr"]) - float(r["psnr"])))
                        d_ssim.append(abs(float(ours[f]["ssim"]) - float(r["ssim"])))
                chk.append({"model": model, "seed": seed, "set": subset, "views": len(d_psnr), "reference": str(ref),
                            "max_abs_diff_psnr": f"{max(d_psnr):.2e}", "max_abs_diff_ssim": f"{max(d_ssim):.2e}"})
        if chk:
            with open(a.output_dir / "selfcheck_heldout.tsv", "w", newline="") as f:
                w = csv.DictWriter(f, list(chk[0]), delimiter="\t"); w.writeheader(); w.writerows(chk)
    print(open(a.output_dir / "summary.tsv").read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--output-dir", type=Path, required=True)
    r.add_argument("--units", default=None, help=f"comma-separated model@near; default order: {','.join(ORDER)}")
    r.add_argument("--device", default="cuda")
    r.add_argument("--limit", type=int, default=0, help="smoke test: first N views per set")
    s = sub.add_parser("summary"); s.add_argument("--output-dir", type=Path, required=True)
    s.add_argument("--per-view", type=Path, default=None,
                   help="output of collect_per_view.py: compare the held-out scores with those of evaluate_images.py")
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
