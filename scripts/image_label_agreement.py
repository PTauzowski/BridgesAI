#!/usr/bin/env python
"""How far the image and the labels of the two-model system disagree at the near plane of 0.2 (Section 4.5). CPU only.

    python scripts/image_label_agreement.py --out <dir>

The labels of the two-model system come from the joint model and its image from the RGB model; the joint model's own
image is rendered from the same Gaussians as the labels. Per held-out view (undistorted packages, seed 29):
  mismatch  = share of the pixels LABELLED as structure where the two-model image differs from the joint model's image
              by more than 0.1 (mean absolute difference over RGB, scale [0, 1]);
  baseline  = the same share over the pixels labelled as background.
A mismatch well above the baseline means that the label map marks structure where the image shows something else.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from paths import package  # noqa: E402

JOINT = package("joint", 29, "undistorted", "0.2")
TWO_MODEL = package("two_model", 29, "undistorted", "0.2")


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--thr", type=float, default=0.1)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    ds = load_dataset(resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig)))
    sp = load_split(REPO / "splits/stage1_primary.json", expected_manifest_sha256=ds.manifest.sha256)
    meta = {k: {int(v["input_image_id"]): v for v in json.loads((p / "metadata.json").read_text())["views"]} for k, p in (("joint", JOINT), ("two_model", TWO_MODEL))}
    rows, summ = [], {}
    for sub in ("val_interpolation", "val_extrapolation"):
        mm, bb = [], []
        for f in getattr(sp, sub):
            f = int(f); valid = ds.get(f).valid.numpy().astype(bool)
            rd = np.asarray(Image.open(TWO_MODEL / meta["two_model"][f]["rgb_png"])).astype(float)[..., :3] / 255
            rj = np.asarray(Image.open(JOINT / meta["joint"][f]["rgb_png"])).astype(float)[..., :3] / 255
            lab = np.asarray(Image.open(JOINT / meta["joint"][f]["semantic_png"]))
            diff = np.abs(rd - rj).mean(-1) > a.thr
            st, bg = valid & (lab > 0), valid & (lab == 0)
            m = float(diff[st].mean()) if st.any() else None; b = float(diff[bg].mean()) if bg.any() else None
            rows.append({"set": sub[4:9], "frame": f, "structure_px": int(st.sum()), "mismatch": m, "baseline": b})
            if m is not None:
                mm.append(m); bb.append(b)
        summ[sub[4:9]] = {"mean_mismatch": statistics.fmean(mm), "mean_baseline": statistics.fmean(bb),
                          "worst5": sorted(((r["frame"], round(r["mismatch"], 3)) for r in rows if r["set"] == sub[4:9] and r["mismatch"] is not None), key=lambda t: -t[1])[:5]}
    (a.out / "label_image_agreement.json").write_text(json.dumps({"threshold": a.thr, "summary": summ, "per_view": rows}, indent=1) + "\n")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
