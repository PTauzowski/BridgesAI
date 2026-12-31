#!/usr/bin/env python
"""Do SSIM and LPIPS rank the methods the same way against the ORIGINAL photographs? (Section 4.7). CPU only.

    python scripts/scores_against_original_photos.py --out <dir>

The seed-29 package of every method in undistorted image space at the near plane of 0.2 (NeRFs: constant ray bound of
0.2) is moved into the original camera image space with the re-distortion code of our own export
(icshm.export.distortion: cubic RGB, nearest-neighbour labels, the cameras' SIMPLE_RADIAL parameters) and scored with
scripts/evaluate_package.py against the original photographs, every pixel valid.
Control: our joint model re-distorted from its 8-bit PNG files against our original-space package, which is
re-distorted from the float render; the difference is the cost of re-distorting an 8-bit image.
"""

from __future__ import annotations

import os
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from paths import baseline, package  # noqa: E402

TEMPLATE = package("joint", 29, "distorted", "0.2")
METHODS = {"ours joint (re-distorted PNG)": package("joint", 29, "undistorted", "0.2"),
           "ours two-model (re-distorted PNG)": package("two_model", 29, "undistorted", "0.2"),
           "nerfacto": baseline("nerfacto", 29, "constant0.2") / "package",
           "nerfacto no app.": baseline("nerfacto-noapp", 29, "constant0.2") / "package",
           "Semantic-NeRF": baseline("semantic-nerf", 29, "constant0.2") / "package",
           "Semantic-NeRF no app.": baseline("semantic-nerf-noapp", 29, "constant0.2") / "package",
           "Gaussian Grouping": baseline("gaussian-grouping", 29) / "package"}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from icshm.export.distortion import build_redistortion_grid, redistort_labels, redistort_rgb
    tmeta = json.loads((TEMPLATE / "metadata.json").read_text())
    grids = {}
    results = {}
    for name, pkg in METHODS.items():
        slug = name.split(" (")[0].replace(" ", "_").replace(".", "")
        dst = a.out / slug / "package"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(TEMPLATE, dst)
        umeta = {int(v["input_image_id"]): v for v in json.loads((pkg / "metadata.json").read_text())["views"]}
        for v in tmeta["views"]:
            f = int(v["input_image_id"])
            key = tuple(v["params"])
            if key not in grids:
                grids[key] = build_redistortion_grid(v["model"], v["params"], v["width"], v["height"])
            g = grids[key]
            rgb = np.asarray(Image.open(pkg / umeta[f]["rgb_png"]).convert("RGB")).astype(np.float32) / 255.0
            out = np.clip(redistort_rgb(rgb, g, "cubic"), 0, 1)
            Image.fromarray((out * 255.0).astype(np.uint8)).save(dst / v["rgb_png"])
            sp = pkg / umeta[f].get("semantic_png", "")
            if sp.is_file():
                lab = np.asarray(Image.open(sp))
                Image.fromarray(redistort_labels(lab, g).astype(np.uint8)).save(dst / v["semantic_png"])
        lines = []
        for p in sorted(dst.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dst)}")
        (dst / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        r = subprocess.run([sys.executable, str(REPO / "scripts/evaluate_package.py"), "--package-dir", str(dst),
                            "--output", str(a.out / slug / "score.json")], capture_output=True, text=True,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        if r.returncode != 0 or not (a.out / slug / "score.json").exists():
            print(name, "EVAL FAILED", r.stderr[-800:]); continue
        m = json.loads((a.out / slug / "score.json").read_text())["measured"]
        results[name] = {s[4:9]: {k: round(m[s][k], 4) for k in ("pooled_mse_psnr", "mean_ssim", "mean_lpips_alex", "mean_lpips_vgg")} for s in ("val_interpolation", "val_extrapolation")}
        print(name, json.dumps(results[name]), flush=True)
        shutil.rmtree(dst / "rgb"); shutil.rmtree(dst / "semantic")
    (a.out / "scores_against_original_photos.json").write_text(json.dumps(results, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
