#!/usr/bin/env python
"""Collect the scores of all finished runs into tables. CPU only; nothing is recomputed.

    python scripts/collect_results.py --output-dir $WORK/results/tables

Reads the folder layout of scripts/paths.py and writes, for whatever has been run so far:
  our_models.tsv, our_models_mean.tsv     every evaluation of our models: near-plane, reset, label-gradient, label-weight
                                          and surfel runs (Tables 1, 2, 5, 6 and 7)
  packages.tsv, packages_mean.tsv         two-model system, joint model and baselines, scored from PNG files (Tables 8,
                                          10 and 12)
  dtu.tsv, dtu_mean.tsv                   DTU scores per scan and their means (Table 14)
  cost.tsv                                training time and peak GPU memory above idle, where they were measured (Table 17)
The *_mean files hold the mean over the seeds. psnr is pooled over all pixels of a view set, mean_view_psnr is
the mean over its views. lpips uses AlexNet features, lpips_vgg VGG features. mIoU is the mean over deck,
cable, tower and foundation. "failed" counts the views below 12 dB.
The second split has its own tables (scripts/second_split_tables.py), as do the bootstrap intervals
(scripts/bootstrap_intervals.py) and the point clouds (scripts/bridge_cloud_measures.py).
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RUNS  # noqa: E402

SETS = {"interpolation": "val_interpolation", "extrapolation": "val_extrapolation"}
CLASSES = {"1": "deck", "2": "cable", "3": "tower", "4": "foundation"}
SCORES = ["psnr", "mean_view_psnr", "ssim", "lpips", "lpips_vgg", "lowest_view_psnr", "failed", "miou"] + [f"iou_{c}" for c in CLASSES.values()]


def labels(block):
    if block.get("structural_miou") is None:
        return {}
    return {"miou": block["structural_miou"], **{f"iou_{n}": block["per_class_iou"].get(k) for k, n in CLASSES.items()}}


def our_models(runs):
    for ev in sorted((runs / "ours").glob("*/eval/*_near*")):
        m = re.fullmatch(r"(rgb|sem)_near([\d.]+)", ev.name)
        if not m or m[1] != "rgb" or not (ev / "metrics.json").exists():
            continue
        model, seed = ev.parents[1].name.rsplit("_s", 1)
        met = json.loads((ev / "metrics.json").read_text())
        sem = ev.with_name(f"sem_near{m[2]}") / "semantic_metrics.json"
        sem = json.loads(sem.read_text())["subsets"] if sem.exists() else None
        for name, key in SETS.items():
            psnr = [float(r["psnr"]) for r in csv.DictReader(open(ev / f"per_view_{key}.csv"))]
            s = met[key]
            yield {"model": model, "near": m[2], "set": name, "seed": seed, "psnr": s["pooled_mse_psnr"],
                   "mean_view_psnr": sum(psnr) / len(psnr), "ssim": s["mean_ssim"], "lpips": s["mean_lpips_alex"],
                   "lpips_vgg": s.get("mean_lpips_vgg"), "lowest_view_psnr": min(psnr), "failed": sum(p < 12 for p in psnr),
                   **(labels(sem[key]["model"]) if sem else {})}


def packages(runs):
    found = [(p.parents[1].name.rsplit("_s", 1) + [p.parent.name], p) for p in sorted((runs / "ours").glob("*/*/evaluation.json"))]
    for p in sorted((runs / "baselines").glob("**/evaluation.json")):
        rel = p.relative_to(runs / "baselines").parts
        found.append(([rel[0], rel[1][1:], rel[2] if len(rel) > 3 else "native"], p))
    for (method, seed, setting), p in found:
        d = json.loads(p.read_text())
        meta = p.parent / "package/metadata.json"
        has_images = not meta.exists() or json.loads(meta.read_text()).get("rgb_available", True)
        for name, key in SETS.items():
            s = d["measured"].get(key)
            if not s:
                continue
            row = {"model": method, "near": setting, "set": name, "seed": seed}
            if has_images:
                psnr = [r["psnr"] for r in s["per_view"]]
                row.update(psnr=s["pooled_mse_psnr"], mean_view_psnr=sum(psnr) / len(psnr), ssim=s["mean_ssim"],
                           lpips=s["mean_lpips_alex"], lpips_vgg=s.get("mean_lpips_vgg"),
                           lowest_view_psnr=min(psnr), failed=sum(x < 12 for x in psnr))
            if not method.startswith("nerfacto"):          # nerfacto predicts no labels
                row.update(labels(s))
            yield row


def dtu(runs):
    for p in sorted((runs / "dtu").glob("**/dtu_eval.json")):
        rel = p.relative_to(runs / "dtu").parts
        d = json.loads(p.read_text())
        seed = next((x[1:] for x in rel if re.fullmatch(r"s\d+", x)), "-")
        method = "/".join(x for x in rel[:-1] if not re.fullmatch(r"s\d+|scan\d+", x))
        yield {"model": method, "near": "-", "set": next(x for x in rel if x.startswith("scan")), "seed": seed,
               "accuracy_mm": d["mean_d2s"], "completeness_mm": d["mean_s2d"], "overall_mm": d["overall"]}


def cost(runs):
    for p in sorted(runs.parent.glob("**/*.train_seconds")):
        stem = Path(str(p)[: -len(".train_seconds")])
        row = {"run": str(stem.relative_to(runs.parent)), "train_seconds": p.read_text().strip()}
        idle, use = Path(f"{stem}.gpu_idle.txt"), Path(f"{stem}.gpu_mem.tsv")
        if idle.exists() and use.exists():
            base = [float(x) for x in idle.read_text().split()]
            peak = [float(x.split("\t")[1]) for x in use.read_text().splitlines()]
            if base and peak:
                row["peak_gpu_mib_above_idle"] = f"{max(peak) - sum(base) / len(base):.0f}"
        yield row


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else "" if v is None else v


def write(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", restval="", lineterminator="\n")
        w.writeheader()
        w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)
    print(f"{len(rows):5d} rows -> {path}")


def seed_means(rows, scores, over_sets=False):
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["near"], "mean of scans" if over_sets else r["set"]), []).append(r)
    out = []
    for (model, near, s), rs in groups.items():
        row = {"model": model, "near": near, "set": s, "seed": "mean of " + " ".join(sorted({r["seed"] for r in rs}))}
        for k in scores:
            v = [float(r[k]) for r in rs if r.get(k) is not None]
            if len(v) == len(rs):
                row[k] = min(v) if k == "lowest_view_psnr" else sum(v) if k == "failed" else sum(v) / len(v)
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    key = ["model", "near", "set", "seed"]
    for name, rows, scores in (("our_models", list(our_models(a.runs)), SCORES), ("packages", list(packages(a.runs)), SCORES),
                               ("dtu", list(dtu(a.runs)), ["accuracy_mm", "completeness_mm", "overall_mm"])):
        if rows:
            write(a.output_dir / f"{name}.tsv", rows, key + scores)
            write(a.output_dir / f"{name}_mean.tsv", seed_means(rows, scores, over_sets=name == "dtu"), key + scores)
    rows = list(cost(a.runs))
    if rows:
        write(a.output_dir / "cost.tsv", rows, ["run", "train_seconds", "peak_gpu_mib_above_idle"])


if __name__ == "__main__":
    main()
