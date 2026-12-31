#!/usr/bin/env python
"""More measures on the 12 held-out views with manually drawn cables and hangers (Section 4.6.1). CPU only.

    python scripts/cable_members.py band   --masks <dir> --out <file.tsv>
    python scripts/cable_members.py depth  --masks <dir> --maps <dir of render_views.py maps> --out <file.tsv>
    python scripts/cable_members.py figure --masks <dir> --out <file without suffix>

Input masks (not part of this repository, see README.md): for view number NN and frame F
  NN_frameF_members.png        RGBA, the manually drawn cables and hangers in red (alpha > 0 and red > 128);
  NN_frameF_not_evaluated.png  RGBA, optional: any pixel with alpha > 0 is excluded.
Region = the annotated cable region dilated by 2 px without the excluded pixels (as in cable_centrelines.py).

band    share of the annotated cable region labelled cable, split by the distance to its edge (within 2 px, 2-4 px,
        interior) and, in the interior, into cable members and the rest, by (a) the manual mask dilated by 1 px and (b)
        the ridge filter of scripts/cable_band.py; false cable outside the region within and beyond 4 px. Models: joint,
        label gradient stopped at step 10,000, class scores on the frozen RGB model, SegFormer on our RGB renders.
depth   RGB model against joint model on the member pixels where both opacities exceed 0.5: median and 95th percentile
        of the depth difference in metres (830 m per unit) and in per cent, share above 10 %; for comparison the same
        over the whole annotated region.
figure  three views: crop of the photograph with the drawn members, and the cable labels of three models (seed 29).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from paths import WORK, baseline  # noqa: E402

LABEL_MAPS = WORK / "label_maps"   # output of render_views.py labels, one folder per model (--labels)
LABELS = {
    "joint": lambda s: LABEL_MAPS / f"joint_s{s}",
    "stop_at_10k": lambda s: LABEL_MAPS / f"joint_stop10k_s{s}",
    "frozen_rgb": lambda s: LABEL_MAPS / f"joint_frozen_rgb_s{s}",
    "segformer_on_our_rgb": lambda s: baseline("segformer", s, "on_our_renders") / "package/semantic",
}
M_PER_UNIT = 830.0


def views(masks):
    out = []
    for p in sorted(masks.glob("*_frame*_members.png")):
        m = re.match(r"(\d+_frame(\d+))_members\.png", p.name)
        out.append((m.group(1), int(m.group(2))))
    return out


def rgba(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGBA"))


def load_view(ds, masks, v, f):
    from scipy.ndimage import binary_dilation
    s = ds.get(f)
    valid = s.valid.numpy().astype(bool)
    env = (s.semantic.numpy() == 2) & valid
    L = rgba(masks / f"{v}_members.png")
    member = (L[..., 3] > 0) & (L[..., 0] > 128)
    ne_p = masks / f"{v}_not_evaluated.png"
    noeval = rgba(ne_p)[..., 3] > 0 if ne_p.exists() else np.zeros_like(env)
    region = binary_dilation(env, iterations=2) & ~noeval & valid
    return s, valid, env, member, noeval, region


def dataset():
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.utils.config import DatasetConfig, load_config, resolve_config
    ds = load_dataset(resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig)))
    split = load_split(REPO / "splits/stage1_primary.json", expected_manifest_sha256=ds.manifest.sha256)
    setof = {f: "val_interpolation" for f in split.val_interpolation} | {f: "val_extrapolation" for f in split.val_extrapolation}
    return ds, setof


def write(rows, path, note=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        if note:
            fh.write(f"# {note}\n")
        w = csv.DictWriter(fh, cols, delimiter="\t", restval="", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(open(path).read())


def proxy_member(s, interior):
    from skimage.filters import sato
    grey = s.rgb.mean(0).numpy()
    r = sato(grey, sigmas=(1, 2, 3), black_ridges=True) + sato(grey, sigmas=(1, 2, 3), black_ridges=False)
    thr = np.percentile(r[interior], 90) if interior.any() else np.inf
    return interior & (r >= thr)


def cmd_band(a):
    from PIL import Image
    from scipy.ndimage import binary_dilation, distance_transform_edt
    ds, setof = dataset()
    acc = {}
    for v, f in views(a.masks):
        s, valid, env, member, noeval, region = load_view(ds, a.masks, v, f)
        gt = s.semantic.numpy() == 2
        d_in, d_out = distance_transform_edt(gt), distance_transform_edt(~gt)
        interior = gt & (d_in > 4) & valid & ~noeval
        mem_manual = interior & binary_dilation(member, iterations=1)
        mem_proxy = proxy_member(s, interior)
        base = {"b2": gt & (d_in <= 2) & valid & ~noeval, "b2_4": gt & (d_in > 2) & (d_in <= 4) & valid & ~noeval}
        parts = {"manual": dict(base, interior_member=mem_manual, interior_other=interior & ~mem_manual),
                 "proxy": dict(base, interior_member=mem_proxy, interior_other=interior & ~mem_proxy)}
        near_out = (~gt) & (d_out <= 4) & valid; far_out = (~gt) & (d_out > 4) & valid
        for name, d in LABELS.items():
            for seed in (17, 29, 43):
                p = d(seed) / f"{f}.png"
                if not p.exists():
                    continue
                pr = np.asarray(Image.open(p)) == 2
                for kind, msk in parts.items():
                    for grp in (setof[f], "all"):
                        k = acc.setdefault((name, seed, kind, grp), {q: [0, 0] for q in msk} | {"fa_near": 0, "fa_far": 0, "env": 0, "views": 0})
                        for q, m in msk.items():
                            k[q][0] += int((pr & m).sum()); k[q][1] += int(m.sum())
                        k["fa_near"] += int((pr & near_out).sum()); k["fa_far"] += int((pr & far_out).sum())
                        k["env"] += int((gt & valid).sum()); k["views"] += 1
    rows = []
    for (name, seed, kind, grp), k in sorted(acc.items()):
        r = {"model": name, "seed": seed, "member_mask": kind, "views": grp, "n_views": k["views"]}
        for q in ("b2", "b2_4", "interior_member", "interior_other"):
            r[f"recall_{q}"] = k[q][0] / k[q][1] if k[q][1] else None
        r["false_alarm_within_4px_share_of_envelope"] = k["fa_near"] / k["env"]
        r["false_alarm_beyond_4px_share_of_envelope"] = k["fa_far"] / k["env"]
        for q in ("interior_member", "interior_other"):
            r[f"px_{q}"] = k[q][1]
        rows.append(r)
    out = []
    num = [c for c in rows[0] if c.startswith(("recall", "false"))]
    for r in rows:
        out.append({c: (f"{x:.4f}" if isinstance(x, float) else x) for c, x in r.items()})
    for key in dict.fromkeys((r["model"], r["member_mask"], r["views"]) for r in rows):
        rr = [r for r in rows if (r["model"], r["member_mask"], r["views"]) == key]
        out.append({"model": key[0], "seed": "mean", "member_mask": key[1], "views": key[2], "n_views": rr[0]["n_views"],
                    **{c: f"{np.mean([r[c] for r in rr]):.4f}" for c in num}})
    write(out, a.out, "12 views; interior member/other split by the manual mask (dilated 1 px) or the ridge-filter proxy")


def cmd_depth(a):
    ds, setof = dataset()
    rows = []
    for seed in (17, 29, 43):
        acc = {}
        for v, f in views(a.masks):
            s, valid, env, member, noeval, region = load_view(ds, a.masks, v, f)
            zr = np.load(a.maps / f"rgb_s{seed}" / f"{f}_depth_alpha.npz"); zj = np.load(a.maps / f"joint_s{seed}" / f"{f}_depth_alpha.npz")
            dr, dj = zr["depth"].astype(np.float64), zj["depth"].astype(np.float64)
            both = (zr["alpha"].astype(np.float32) > 0.5) & (zj["alpha"].astype(np.float32) > 0.5)
            for part, m in (("members", member & region), ("envelope", env & ~noeval)):
                k = m & both
                for grp in (setof[f], "all"):
                    e = acc.setdefault((part, grp), {"x": [], "y": [], "n": 0})
                    e["x"].append(dr[k]); e["y"].append(dj[k]); e["n"] += int(m.sum())
        for (part, grp), e in sorted(acc.items()):
            x, y = np.concatenate(e["x"]), np.concatenate(e["y"])
            diff = x - y; ad = np.abs(diff) * M_PER_UNIT; rel = 100 * np.abs(diff) / ((x + y) / 2)
            rows.append({"seed": seed, "pixels": part, "views": grp, "px": e["n"], "both_opaque_px": len(x),
                         "median_abs_diff_m": np.median(ad), "p95_abs_diff_m": np.percentile(ad, 95),
                         "median_abs_diff_pct": np.median(rel), "p95_abs_diff_pct": np.percentile(rel, 95),
                         "signed_median_rgb_minus_joint_m": np.median(diff) * M_PER_UNIT,
                         "share_rel_diff_above_10pct": float((rel > 10).mean()), "median_depth_m": np.median((x + y) / 2) * M_PER_UNIT})
    num = [c for c in rows[0] if c not in ("seed", "pixels", "views")]
    out = [{c: (f"{x:.4f}" if isinstance(x, float) else x) for c, x in r.items()} for r in rows]
    for key in dict.fromkeys((r["pixels"], r["views"]) for r in rows):
        rr = [r for r in rows if (r["pixels"], r["views"]) == key]
        out.append({"seed": "mean", "pixels": key[0], "views": key[1], **{c: f"{np.mean([r[c] for r in rr]):.4f}" for c in num}})
        out.append({"seed": "range", "pixels": key[0], "views": key[1], **{c: f"{min(r[c] for r in rr):.4f}-{max(r[c] for r in rr):.4f}" for c in num}})
    write(out, a.out, "RGB vs joint depth on the manual member pixels of the 12 views (near 0.2); envelope rows for the same views")


def cmd_figure(a):
    from PIL import Image
    from scipy.ndimage import uniform_filter
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds, setof = dataset()
    vs = views(a.masks)
    # three views with the most member length inside the region; crop 300 x 225 px around the densest member area
    scored = []
    for v, f in vs:
        s, valid, env, member, noeval, region = load_view(ds, a.masks, v, f)
        scored.append(((member & region).sum(), v, f))
    chosen = [x[1:] for x in sorted(scored, reverse=True)[: a.n_views]]
    cols = [("photograph, manual members", None), ("joint model", "joint"), ("label gradient stopped at 10k", "stop_at_10k"),
            ("SegFormer on our RGB render", "segformer_on_our_rgb")]
    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(12, 2.55 * len(chosen)), squeeze=False)
    for i, (v, f) in enumerate(chosen):
        s, valid, env, member, noeval, region = load_view(ds, a.masks, v, f)
        dens = uniform_filter((member & region).astype(np.float32), 101)
        cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
        h, w = 225, 300
        y0 = int(min(max(cy - h // 2, 0), dens.shape[0] - h)); x0 = int(min(max(cx - w // 2, 0), dens.shape[1] - w))
        crop = (slice(y0, y0 + h), slice(x0, x0 + w))
        photo = np.clip(s.rgb.permute(1, 2, 0).numpy(), 0, 1)
        for j, (title, src) in enumerate(cols):
            im = photo[crop].copy()
            if src is None:
                m = member[crop]; im[m] = [1, 0, 0]
            else:
                pr = np.asarray(Image.open(LABELS[src](29) / f"{f}.png"))[crop] == 2
                im[pr] = 0.45 * im[pr] + 0.55 * np.array([1.0, 0.85, 0.0])
            ax = axes[i, j]
            ax.imshow(im, interpolation="nearest"); ax.contour(env[crop], levels=[0.5], colors="cyan", linewidths=0.5)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"view {f}\n({'interp.' if 'inter' in setof[f] else 'extrap.'})", fontsize=8)
    fig.text(0.5, 0.004, "red: manual cable members; yellow: predicted cable label (seed 29, near 0.2); cyan: annotated "
             "cable envelope", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix(".pdf"), dpi=300); fig.savefig(a.out.with_suffix(".png"), dpi=300)
    print("views", chosen)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("band"); p.add_argument("--masks", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("depth"); p.add_argument("--masks", type=Path, required=True); p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("figure"); p.add_argument("--masks", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-views", type=int, default=3)
    for p in sub.choices.values():
        p.add_argument("--labels", type=Path, default=None, help="folder of label maps (default $WORK/label_maps)")
    a = ap.parse_args()
    global LABEL_MAPS
    LABEL_MAPS = a.labels or LABEL_MAPS
    {"band": cmd_band, "depth": cmd_depth, "figure": cmd_figure}[a.cmd](a)


if __name__ == "__main__":
    main()
