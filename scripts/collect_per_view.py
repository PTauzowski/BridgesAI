#!/usr/bin/env python
"""Collect the per-view image scores (PSNR, SSIM, LPIPS) of our models and the baselines at the near plane of 0.2 into one
folder, the input of scripts/bootstrap_intervals.py (Table 11) and of the per-view plots.

    python scripts/collect_per_view.py --output-dir <dir>

Nothing is recomputed. Our models: per_view_val_<set>.csv of scripts/evaluate_images.py. Baselines: the per_view list of
evaluation.json written by scripts/evaluate_package.py (undistorted image space). lpips = LPIPS with AlexNet features.
Writes <method>_s<seed>_<set>.csv and sources.tsv.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import baseline, evaluation  # noqa: E402

NS = ("nerfacto", "nerfacto-noapp", "semantic-nerf", "semantic-nerf-noapp")


def sources(seed):
    for m in ("plain", "rgb", "joint"):
        yield f"{m}_near0.2", evaluation(f"{m}_s{seed}", "rgb", "0.2")
    yield "gaussian_grouping", baseline("gaussian-grouping", seed) / "evaluation.json"
    for name in NS:
        yield f"{name}_axial0.2", baseline(name, seed, "axial0.2") / "evaluation.json"
        yield f"{name}_const0.2", baseline(name, seed, "constant0.2") / "evaluation.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    out = ap.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    log = [["file", "method", "seed", "view_set", "n_views", "mean_psnr", "source", "source_sha256"]]
    missing = []
    for seed in (17, 29, 43):
        for method, src in sources(seed):
            for vs in ("interpolation", "extrapolation"):
                if src.suffix == ".json":
                    if not src.exists():
                        missing.append(f"{method} s{seed} {vs}: {src}"); continue
                    d = json.loads(src.read_text())
                    assert d.get("output_space") == "undistorted", src
                    rows = [(r["frame_id"], r["psnr"], r["ssim"], r["lpips_alex"]) for r in d["measured"][f"val_{vs}"]["per_view"]]
                    s = src
                else:
                    s = src / f"per_view_val_{vs}.csv"
                    if not s.exists():
                        missing.append(f"{method} s{seed} {vs}: {s}"); continue
                    rows = [(r["frame_id"], r["psnr"], r["ssim"], r["lpips_alex"]) for r in csv.DictReader(open(s))]
                name = f"{method}_s{seed}_{vs}.csv"
                with open(out / name, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["frame_id", "psnr", "ssim", "lpips"])
                    w.writerows(rows)
                mp = sum(float(r[1]) for r in rows) / len(rows)
                log.append([name, method, seed, vs, len(rows), f"{mp:.4f}", str(s), sha(s)])
    with open(out / "sources.tsv", "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(log)
    print(f"{len(log) - 1} files written")
    for m in missing:
        print("MISSING", m)


if __name__ == "__main__":
    main()
