#!/usr/bin/env python
"""Table 9: predicted cable labels against manually drawn cables and hangers in 12 held-out views. CPU only.

    python scripts/cable_centrelines.py --masks <dir> --labels <dir of label maps> --out <file.tsv>

Input masks (not part of this repository, see README.md): for view number NN and frame F
  NN_frameF_members.png        RGBA, the manually drawn cables and hangers in red (alpha > 0 and red > 128);
  NN_frameF_not_evaluated.png  RGBA, optional: any pixel with alpha > 0 is excluded.
Definitions (pixels of the undistorted 1320 x 989 image):
  region         the annotated cable region of the benchmark dilated by 2 px, without the excluded pixels, inside the
                 validity mask.
  reference      skeleton of the member mask inside the region.
  predicted      skeleton of the predicted cable label (class 2) inside the region.
  precision      share of the predicted centreline within the tolerance (2 or 4 px) of the reference centreline.
  recall         share of the reference centreline within the tolerance of the predicted centreline.
  member_labelled_cable      share of the member pixels labelled cable;
  nonmember_labelled_cable   share of the other pixels of the region (sky and water between the hangers) labelled cable;
  nonmember_labelled_cable_buffer2   the same without the pixels within 2 px of the member mask, because the drawn
                 strokes are thinner than the thickest cables;
  outside_region_cable_share_of_envelope   predicted cable outside the region, relative to the area of the region.
Pixel counts are pooled over the views, per model and seed; then the mean over the seeds.
Methods: joint model, its prefix at step 10,000, label gradient stopped at step 10,000, class scores on the frozen RGB
model, Semantic-NeRF with and without appearance codes (constant ray bound of 0.2), Gaussian Grouping, SegFormer on our
RGB renders and on the photographs.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from paths import SEEDS, baseline  # noqa: E402


def sources(labels):
    """name -> seed -> folder with <frame>.png label maps; `labels`: output of render_views.py labels, one per model"""
    pkg = "package/semantic"
    return {
        "joint": {s: labels / f"joint_s{s}" for s in SEEDS},
        "joint_prefix10k": {s: labels / f"joint_prefix10k_s{s}" for s in SEEDS},
        "stop_at_10k": {s: labels / f"joint_stop10k_s{s}" for s in SEEDS},
        "frozen_rgb": {s: labels / f"joint_frozen_rgb_s{s}" for s in SEEDS},
        "semantic_nerf": {s: baseline("semantic-nerf", s, "constant0.2") / pkg for s in SEEDS},
        "semantic_nerf_noapp": {s: baseline("semantic-nerf-noapp", s, "constant0.2") / pkg for s in SEEDS},
        "gaussian_grouping": {s: baseline("gaussian-grouping", s) / pkg for s in SEEDS},
        "segformer_on_our_rgb": {s: baseline("segformer", s, "on_our_renders") / pkg for s in SEEDS},
        "segformer_on_photos": {s: baseline("segformer", s, "on_photos") / pkg for s in SEEDS},
    }


def space_ok(d):
    m = d.parent / "metadata.json"
    if not m.exists():
        return True, "our own render (undistorted)"
    sp = json.loads(m.read_text()).get("output_space")
    return sp == "undistorted", f"output_space={sp}"


def load_png(p):
    from PIL import Image
    return np.asarray(Image.open(p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True, help="folder with <model>_s<seed>/<frame>.png of render_views.py labels")
    ap.add_argument("--per-view-out", type=Path, default=None)
    ap.add_argument("--margin", type=int, default=2, help="dilation of the annotated region in px (2 in the paper; "
                    "0 = control inside the original region)")
    a = ap.parse_args()
    from scipy.ndimage import binary_dilation, distance_transform_edt
    from skimage.morphology import skeletonize
    from icshm.data.dataset import load_dataset
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    ds = load_dataset(resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig)))
    pat = "_members.png"
    views = sorted((int(re.match(r"(\d+)_frame(\d+)", p.name).group(2)), p) for p in a.masks.glob(f"*_frame*{pat}"))
    assert views, f"no *{pat} in {a.masks}"
    geo = {}
    for f, p in views:
        s = ds.get(f)
        valid = s.valid.numpy().astype(bool)
        env = (s.semantic.numpy() == 2) & valid
        img = load_png(p)
        member = (img[..., 3] > 0) & (img[..., 0] > 128) if img.ndim == 3 and img.shape[2] == 4 else img > 0
        ne = p.with_name(p.name.replace(pat, "_not_evaluated.png"))
        noeval = (load_png(ne)[..., 3] > 0) if ne.exists() else np.zeros_like(env)
        region = (binary_dilation(env, iterations=a.margin) if a.margin else env) & ~noeval & valid
        member &= region
        ref = skeletonize(member)
        nonmem_b2 = region & ~binary_dilation(member, iterations=2)
        geo[f] = dict(region=region, member=member, ref=ref, env=env, nonmem_b2=nonmem_b2,
                      d_ref=distance_transform_edt(~ref) if ref.any() else np.full(ref.shape, np.inf))
    rows, skipped, pv = [], [], []
    for name, seeds in sources(a.labels).items():
        for seed, d in seeds.items():
            if not d.exists():
                skipped.append(f"{name} s{seed}: missing {d}"); continue
            ok, why = space_ok(d)
            if not ok:
                skipped.append(f"{name} s{seed}: {why}"); continue
            acc = dict(pred_px=0, pred_ok2=0, pred_ok4=0, ref_px=0, ref_ok2=0, ref_ok4=0, mem=0, mem_c=0, non=0, non_c=0,
                       nb2=0, nb2_c=0, outside=0, env=0, views=0)
            for f, g in geo.items():
                p = d / f"{f}.png"
                if not p.exists():
                    continue
                lab = load_png(p)
                cab = lab == 2
                pred = skeletonize(cab & g["region"])
                acc["views"] += 1
                dp = distance_transform_edt(~pred) if pred.any() else np.full(pred.shape, np.inf)
                acc["pred_px"] += int(pred.sum())
                acc["pred_ok2"] += int((g["d_ref"][pred] <= 2).sum()); acc["pred_ok4"] += int((g["d_ref"][pred] <= 4).sum())
                acc["ref_px"] += int(g["ref"].sum())
                acc["ref_ok2"] += int((dp[g["ref"]] <= 2).sum()); acc["ref_ok4"] += int((dp[g["ref"]] <= 4).sum())
                acc["mem"] += int(g["member"].sum()); acc["mem_c"] += int((cab & g["member"]).sum())
                nm = g["region"] & ~g["member"]
                acc["non"] += int(nm.sum()); acc["non_c"] += int((cab & nm).sum())
                acc["outside"] += int((cab & ~g["region"]).sum()); acc["env"] += int(g["env"].sum())
                acc["nb2"] += int(g["nonmem_b2"].sum()); acc["nb2_c"] += int((cab & g["nonmem_b2"]).sum())
                if a.per_view_out:
                    sp, so2, so4 = int(pred.sum()), int((g["d_ref"][pred] <= 2).sum()), int((g["d_ref"][pred] <= 4).sum())
                    sr = int(g["ref"].sum())
                    pv.append({"model": name, "seed": seed, "frame": f, "ref_centreline_px": sr, "pred_centreline_px": sp,
                               "precision_2px": f"{so2 / sp:.4f}" if sp else "", "recall_2px": f"{(dp[g['ref']] <= 2).sum() / sr:.4f}" if sr else "",
                               "precision_4px": f"{so4 / sp:.4f}" if sp else "", "recall_4px": f"{(dp[g['ref']] <= 4).sum() / sr:.4f}" if sr else "",
                               "member_labelled_cable": f"{(cab & g['member']).sum() / max(g['member'].sum(), 1):.4f}",
                               "nonmember_labelled_cable": f"{(cab & nm).sum() / max(nm.sum(), 1):.4f}",
                               "nonmember_labelled_cable_buffer2": f"{(cab & g['nonmem_b2']).sum() / max(g['nonmem_b2'].sum(), 1):.4f}"})
            if not acc["views"]:
                skipped.append(f"{name} s{seed}: no label map for these frames"); continue
            div = lambda x, y: x / y if y else None
            rows.append({"model": name, "seed": seed, "views": acc["views"], "ref_centreline_px": acc["ref_px"],
                         "pred_centreline_px": acc["pred_px"],
                         "precision_2px": div(acc["pred_ok2"], acc["pred_px"]), "recall_2px": div(acc["ref_ok2"], acc["ref_px"]) or 0.0,
                         "precision_4px": div(acc["pred_ok4"], acc["pred_px"]), "recall_4px": div(acc["ref_ok4"], acc["ref_px"]) or 0.0,
                         "member_labelled_cable": div(acc["mem_c"], acc["mem"]), "nonmember_labelled_cable": div(acc["non_c"], acc["non"]),
                         "nonmember_labelled_cable_buffer2": div(acc["nb2_c"], acc["nb2"]),
                         "outside_region_cable_share_of_envelope": div(acc["outside"], acc["env"])})
    num = ["precision_2px", "recall_2px", "precision_4px", "recall_4px", "member_labelled_cable", "nonmember_labelled_cable",
           "outside_region_cable_share_of_envelope", "nonmember_labelled_cable_buffer2"]
    out = []
    for r in rows:
        out.append({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v)) for k, v in r.items()})
    for m in dict.fromkeys(r["model"] for r in rows):
        rr = [r for r in rows if r["model"] == m]
        if len(rr) > 1:
            out.append({"model": m, "seed": "mean(" + ",".join(str(r["seed"]) for r in rr) + ")", "views": rr[0]["views"],
                        **{k: (f"{np.mean([r[k] for r in rr if r[k] is not None]):.4f}" if any(r[k] is not None for r in rr) else "")
                           for k in num}})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["model", "seed", "views", "ref_centreline_px", "pred_centreline_px"] + num
    with open(a.out, "w", newline="") as fh:
        fh.write("".join(f"# skipped: {s}\n" for s in skipped))
        w = csv.DictWriter(fh, cols, delimiter="\t", restval="", lineterminator="\n"); w.writeheader(); w.writerows(out)
    if a.per_view_out and pv:
        with open(a.per_view_out, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(pv[0]), delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(pv)
    print(open(a.out).read())


if __name__ == "__main__":
    main()
